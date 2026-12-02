//! Minimal reader for the original-format slippage workbook (alib/execution_engine.load_slippage_by_symbol):
//! first worksheet, column A = symbol, column B = cost per contract per fill.  Like the original it expects
//! the symbols as *shared strings*; cells without a <v> value (e.g. inline strings) count as empty.

use crate::config::trim;
use crate::zip;

/// C `strtol`-style lenient integer prefix parse (0 when there are no digits).
fn parse_int_prefix(s: &str, radix: u32) -> i64 {
    let s = s.trim_start_matches(crate::config::is_c_space);
    let (neg, body) = match s.as_bytes().first() {
        Some(b'-') => (true, &s[1..]),
        Some(b'+') => (false, &s[1..]),
        _ => (false, s),
    };
    let mut v: i64 = 0;
    for c in body.chars() {
        match c.to_digit(radix) {
            Some(d) => v = v.saturating_mul(radix as i64).saturating_add(d as i64),
            None => break,
        }
    }
    if neg {
        -v
    } else {
        v
    }
}

pub fn unescape(s: &str) -> String {
    let mut o = String::with_capacity(s.len());
    let mut i = 0;
    while i < s.len() {
        let rest = &s[i..];
        if !rest.starts_with('&') {
            let c = rest.chars().next().unwrap();
            o.push(c);
            i += c.len_utf8();
            continue;
        }
        let Some(semi_rel) = rest.find(';') else {
            o.push('&');
            i += 1;
            continue;
        };
        let ent = &rest[1..semi_rel];
        match ent {
            "amp" => o.push('&'),
            "lt" => o.push('<'),
            "gt" => o.push('>'),
            "quot" => o.push('"'),
            "apos" => o.push('\''),
            _ if ent.starts_with('#') => {
                let v = if ent.len() > 1 && (ent.as_bytes()[1] == b'x' || ent.as_bytes()[1] == b'X') {
                    parse_int_prefix(&ent[2..], 16)
                } else {
                    parse_int_prefix(&ent[1..], 10)
                };
                if v > 0 && v < 128 {
                    o.push(v as u8 as char);
                } else {
                    o.push('?');
                }
            }
            _ => o.push_str(&rest[..=semi_rel]),
        }
        i += semi_rel + 1;
    }
    o
}

/// Text of every element `<tag ...>text</tag>` found in [from, to): concatenated.
fn element_texts(x: &str, from: usize, to: usize, tag: &str) -> String {
    let mut out = String::new();
    let open = format!("<{}", tag);
    let close_tag = format!("</{}>", tag);
    let xb = x.as_bytes();
    let mut p = from;
    loop {
        let Some(rel) = x[p..].find(&open) else { break };
        p += rel;
        if p >= to {
            break;
        }
        let after = p + open.len();
        if after < xb.len() && xb[after] != b'>' && xb[after] != b' ' && xb[after] != b'/' {
            p = after;
            continue;
        }
        let Some(gt_rel) = x[after..].find('>') else { break };
        let gt = after + gt_rel;
        if xb[gt - 1] == b'/' {
            p = gt; // empty element
            continue;
        }
        let Some(close_rel) = x[gt..].find(&close_tag) else { break };
        let close = gt + close_rel;
        out.push_str(&unescape(&x[gt + 1..close]));
        p = close;
    }
    out
}

fn attr(tagtext: &str, name: &str) -> String {
    let key = format!(" {}=\"", name);
    let Some(p) = tagtext.find(&key) else { return String::new() };
    let s = p + key.len();
    match tagtext[s..].find('"') {
        Some(e) => tagtext[s..s + e].to_string(),
        None => String::new(),
    }
}

/// Symbol -> cost in workbook row order with Python `dict` semantics: a repeated symbol keeps its first
/// position and takes the latest value.
pub fn load_slippage_by_symbol(path: &str) -> Result<Vec<(String, f64)>, String> {
    let mut out: Vec<(String, f64)> = Vec::new();
    let mut shared: Vec<String> = Vec::new();
    if zip::has_entry(path, "xl/sharedStrings.xml")? {
        let raw = zip::read_entry_bytes(path, "xl/sharedStrings.xml")?;
        let x = String::from_utf8_lossy(&raw);
        let x: &str = &x;
        let xb = x.as_bytes();
        let mut p = 0usize;
        loop {
            let Some(rel) = x[p..].find("<si") else { break };
            p += rel;
            let Some(gt_rel) = x[p..].find('>') else { break };
            let gt = p + gt_rel;
            if xb[gt - 1] == b'/' {
                shared.push(String::new());
                p = gt;
                continue;
            }
            let Some(close_rel) = x[gt..].find("</si>") else { break };
            let close = gt + close_rel;
            shared.push(element_texts(x, gt, close, "t"));
            p = close;
        }
    }
    let raw = zip::read_entry_bytes(path, "xl/worksheets/sheet1.xml")?;
    let sheet = String::from_utf8_lossy(&raw);
    let sheet: &str = &sheet;
    let sb = sheet.as_bytes();
    let mut p = 0usize;
    loop {
        let Some(rel) = sheet[p..].find("<row") else { break };
        p += rel;
        let Some(gt_rel) = sheet[p..].find('>') else { break };
        let gt = p + gt_rel;
        if sb[gt - 1] == b'/' {
            p = gt;
            continue;
        }
        let Some(row_end_rel) = sheet[gt..].find("</row>") else { break };
        let row_end = gt + row_end_rel;
        let mut values: Vec<String> = Vec::new();
        let mut c = gt;
        loop {
            let Some(rel) = sheet[c..].find("<c") else { break };
            c += rel;
            if c >= row_end {
                break;
            }
            let nx = sb.get(c + 2).copied().unwrap_or(0);
            if nx != b' ' && nx != b'>' && nx != b'/' {
                c += 2; // not a <c> element (e.g. <cols>)
                continue;
            }
            let Some(cgt_rel) = sheet[c..].find('>') else { break };
            let cgt = c + cgt_rel;
            let head = &sheet[c..cgt];
            if sb[cgt - 1] == b'/' {
                values.push(String::new());
                c = cgt;
                continue;
            }
            let Some(cend_rel) = sheet[cgt..].find("</c>") else { break };
            let cend = cgt + cend_rel;
            match sheet[cgt..].find("<v>").map(|r| cgt + r).filter(|&v| v < cend) {
                None => values.push(String::new()), // no <v>: empty (inline strings end up here, exactly as in the original)
                Some(vopen) => {
                    let vclose = sheet[vopen..].find("</v>").map(|r| vopen + r).unwrap_or(sheet.len());
                    let v = unescape(&sheet[vopen + 3..vclose]);
                    if attr(head, "t") == "s" && !shared.is_empty() {
                        let idx = parse_int_prefix(&v, 10);
                        values.push(if idx >= 0 && (idx as usize) < shared.len() { shared[idx as usize].clone() } else { String::new() });
                    } else {
                        values.push(v);
                    }
                }
            }
            c = cend;
        }
        p = row_end;
        if values.len() < 2 {
            continue;
        }
        let symbol = trim(&values[0]);
        if symbol.is_empty() {
            continue;
        }
        let num = trim(&values[1]);
        let Ok(v) = num.parse::<f64>() else { continue };
        match out.iter_mut().find(|(k, _)| k == symbol) {
            Some(e) => e.1 = v,
            None => out.push((symbol.to_string(), v)),
        }
    }
    Ok(out)
}
