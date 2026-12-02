//! Text formatting helpers: Python-compatible float repr (so CSV output matches pandas.to_csv),
//! CSV field quoting, C-style `%g`, and the NumPy .npy header.

/// Splits Rust's `{:e}` rendering ("1.2345e2", "5e-1") into its digits ("12345") and decimal exponent.
fn split_sci(sci: &str) -> (String, i32) {
    let body = sci.strip_prefix('-').unwrap_or(sci);
    let epos = body.find('e').expect("exponent marker");
    let exp10: i32 = body[epos + 1..].parse().expect("exponent");
    (body[..epos].chars().filter(|&c| c != '.').collect(), exp10)
}

/// Number of binary fraction bits of `m * 2^e2` (0 for integers).  A value with `fb` fraction bits has an
/// exact decimal expansion with exactly `fb` fractional digits, the last of which is 5.
#[inline]
fn fraction_bits(m: u64, e2: i32) -> i32 {
    if m == 0 {
        return 0;
    }
    (-(e2 + m.trailing_zeros() as i32)).max(0)
}

/// The shortest decimal digit string that reads back as the same float, as Python's `repr` (David Gay's
/// dtoa), numpy's Dragon4 and Ryu produce it: when the value lies *exactly* halfway between the two
/// shortest candidates, the one with the even last digit wins.
///
/// Rust's own shortest formatting agrees with them everywhere except in that tie, where it rounds up
/// (float32 38266.8125 prints as 38266.813 instead of 38266.812).  So: take Rust's digits, detect the tie
/// exactly, and apply round-half-even.
///   `shortest`     : `format!("{:e}", v)`
///   `frac_bits`    : binary fraction bits of v
///   `exact_digits` : `format!("{:.*e}", p, v)` - correctly rounded digits at any precision `p`
///   `round_trips`  : does this text parse back to v?
fn shortest_digits(shortest: &str, frac_bits: i32, exact_digits: &dyn Fn(usize) -> String, round_trips: &dyn Fn(&str) -> bool) -> (String, i32) {
    let (digits, exp10) = split_sci(shortest);
    let n = digits.len();
    // A tie needs the exact expansion to end one digit after the shortest one: frac_bits == n - exp10.
    if frac_bits > 0 && frac_bits == n as i32 - exp10 {
        let (exact, exact_exp) = split_sci(&exact_digits(n)); // n + 1 significant digits, exact
        if exact_exp == exp10 && exact.len() == n + 1 && exact.ends_with('5') {
            let lower = &exact[..n];
            let last = lower.as_bytes()[n - 1] - b'0';
            let pick: Option<String> = if last % 2 == 0 {
                Some(lower.to_string())
            } else {
                // lower + 1 in the last place (no carry is possible: the last digit is odd, hence < 9 or 9;
                // a 9 would carry into a shorter string, which the shortest search would have returned)
                (last < 9).then(|| format!("{}{}", &lower[..n - 1], last + 1))
            };
            if let Some(pick) = pick {
                if pick != digits && round_trips(&format!("{}e{}", pick, exp10 - (n as i32 - 1))) {
                    return (pick, exp10);
                }
            }
        }
    }
    (digits, exp10)
}

/// Digits + exponent -> Python/numpy style text; `positional` says whether Python prints no exponent.
fn repr_from_digits(digits: &str, exp10: i32, positional: bool, negative: bool) -> String {
    let nd = digits.len() as i32;
    let mut out = String::with_capacity(32);
    if negative {
        out.push('-');
    }
    if positional {
        if exp10 >= 0 {
            if nd <= exp10 + 1 {
                out.push_str(digits);
                for _ in 0..(exp10 + 1 - nd) {
                    out.push('0');
                }
                out.push_str(".0");
            } else {
                out.push_str(&digits[..(exp10 + 1) as usize]);
                out.push('.');
                out.push_str(&digits[(exp10 + 1) as usize..]);
            }
        } else {
            out.push_str("0.");
            for _ in 0..(-exp10 - 1) {
                out.push('0');
            }
            out.push_str(digits);
        }
    } else {
        out.push_str(&digits[..1]);
        if nd > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        out.push('e');
        out.push(if exp10 < 0 { '-' } else { '+' });
        out.push_str(&format!("{:02}", exp10.abs()));
    }
    out
}

/// `repr(float)` in Python: positional for 1e-4 <= |x| < 1e16, otherwise scientific.
pub fn py_repr(v: f64) -> String {
    if v.is_nan() {
        return "nan".to_string();
    }
    if v.is_infinite() {
        return if v < 0.0 { "-inf" } else { "inf" }.to_string();
    }
    let ax = v.abs();
    let positional = ax == 0.0 || (ax >= 1e-4 && ax < 1e16);
    let bits = ax.to_bits();
    let (ef, mf) = ((bits >> 52) as i32, bits & ((1u64 << 52) - 1));
    let fb = if ef == 0 { fraction_bits(mf, -1074) } else { fraction_bits(mf | (1u64 << 52), ef - 1075) };
    let (digits, exp10) = shortest_digits(&format!("{:e}", ax), fb, &|p| format!("{:.*e}", p, ax), &|s| s.parse::<f64>().map(|r| r.to_bits() == bits).unwrap_or(false));
    repr_from_digits(&digits, exp10, positional, v.is_sign_negative())
}

/// `repr(numpy.float32)` (numpy 2.x): positional for 1e-4 <= |x| < 1e6, judged on the exact value.
pub fn py_repr_f32(v: f32) -> String {
    if v.is_nan() {
        return "nan".to_string();
    }
    if v.is_infinite() {
        return if v < 0.0 { "-inf" } else { "inf" }.to_string();
    }
    let av = v.abs();
    let ax = av as f64;
    let positional = ax == 0.0 || (ax >= 1e-4 && ax < 1e6);
    let bits = av.to_bits();
    let (ef, mf) = ((bits >> 23) as i32, (bits & ((1u32 << 23) - 1)) as u64);
    let fb = if ef == 0 { fraction_bits(mf, -149) } else { fraction_bits(mf | (1u64 << 23), ef - 150) };
    let (digits, exp10) = shortest_digits(&format!("{:e}", av), fb, &|p| format!("{:.*e}", p, av), &|s| s.parse::<f32>().map(|r| r.to_bits() == bits).unwrap_or(false));
    repr_from_digits(&digits, exp10, positional, v.is_sign_negative())
}

pub fn csv_field(s: &str) -> String {
    if !s.contains([',', '"', '\n', '\r']) {
        return s.to_string();
    }
    let mut o = String::with_capacity(s.len() + 2);
    o.push('"');
    for c in s.chars() {
        if c == '"' {
            o.push('"');
        }
        o.push(c);
    }
    o.push('"');
    o
}

/// C `printf("%g", v)` (6 significant digits, trailing zeros removed).
pub fn fmt_g(v: f64) -> String {
    if v.is_nan() {
        return "nan".to_string();
    }
    if v.is_infinite() {
        return if v < 0.0 { "-inf" } else { "inf" }.to_string();
    }
    if v == 0.0 {
        return if v.is_sign_negative() { "-0" } else { "0" }.to_string();
    }
    const P: i32 = 6;
    let sci = format!("{:.*e}", (P - 1) as usize, v); // d.ddddde[-]x
    let epos = sci.find('e').unwrap();
    let exp10: i32 = sci[epos + 1..].parse().unwrap();
    let strip = |s: &str| -> String {
        if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            s.to_string()
        }
    };
    if exp10 < -4 || exp10 >= P {
        let mant = strip(&sci[..epos]);
        format!("{}e{}{:02}", mant, if exp10 < 0 { '-' } else { '+' }, exp10.abs())
    } else {
        strip(&format!("{:.*}", (P - 1 - exp10) as usize, v))
    }
}

/// Header of a NumPy .npy v1.0 file holding a column-major (`fortran_order=True`) float32 matrix,
/// including the magic string and the padded dictionary.  The raw little-endian values follow it.
pub fn npy_header_f32_fortran(rows: i64, cols: i64) -> Vec<u8> {
    let mut header = format!("{{'descr': '<f4', 'fortran_order': True, 'shape': ({}, {}), }}", rows, cols);
    let total = 10 + header.len() + 1;
    let pad = (64 - total % 64) % 64;
    for _ in 0..pad {
        header.push(' ');
    }
    header.push('\n');
    let mut out = Vec::with_capacity(10 + header.len());
    out.extend_from_slice(b"\x93NUMPY\x01\x00");
    out.extend_from_slice(&(header.len() as u16).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    out
}

/// Reinterprets a float32 slice as its little-endian bytes (the on-disk layout on x86 / ARM64).
#[inline]
pub fn f32_as_bytes(v: &[f32]) -> &[u8] {
    // SAFETY: f32 has no padding or invalid bit patterns as bytes; the length is scaled accordingly.
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}
#[inline]
pub fn f32_as_bytes_mut(v: &mut [f32]) -> &mut [u8] {
    // SAFETY: every bit pattern is a valid f32 and a valid u8.
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, std::mem::size_of_val(v)) }
}
#[inline]
pub fn i64_as_bytes(v: &[i64]) -> &[u8] {
    // SAFETY: as above.
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}
#[inline]
pub fn i64_as_bytes_mut(v: &mut [i64]) -> &mut [u8] {
    // SAFETY: as above.
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, std::mem::size_of_val(v)) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn float64_repr() {
        assert_eq!(py_repr(1.0), "1.0");
        assert_eq!(py_repr(0.1), "0.1");
        assert_eq!(py_repr(1e-5), "1e-05");
        assert_eq!(py_repr(1e16), "1e+16");
        assert_eq!(py_repr(123456789012345.0), "123456789012345.0");
        assert_eq!(py_repr(1.5e300), "1.5e+300");
        assert_eq!(py_repr(2.5e-7), "2.5e-07");
        assert_eq!(py_repr(-0.0), "-0.0");
        assert_eq!(py_repr(100.0), "100.0");
        assert_eq!(py_repr(-1e9), "-1000000000.0");
        assert_eq!(py_repr(0.6394267984578837), "0.6394267984578837");
    }

    #[test]
    fn float32_repr() {
        assert_eq!(py_repr_f32(0.1), "0.1");
        assert_eq!(py_repr_f32(3.0), "3.0");
        assert_eq!(py_repr_f32(123456.79), "123456.79");
        assert_eq!(py_repr_f32(1e-5), "1e-05");
        assert_eq!(py_repr_f32(1000000.0), "1e+06");
        assert_eq!(py_repr_f32(1234567.0), "1.234567e+06");
        assert_eq!(py_repr_f32(999999.9375), "999999.94");
    }

    #[test]
    fn halfway_ties_round_to_even_like_python() {
        // numpy: repr(np.float32(38266.8125)) == '38266.812' (exactly halfway between ...812 and ...813)
        assert_eq!(py_repr_f32(38266.8125), "38266.812");
        assert_eq!(py_repr_f32(-38266.8125), "-38266.812");
        // Python: repr(1 + 2**-17) == '1.0000076293945312' ; repr(1 + 3 * 2**-17) == '1.0000228881835938'
        assert_eq!(py_repr(1.0 + (2.0f64).powi(-17)), "1.0000076293945312");
        assert_eq!(py_repr(1.0 + 3.0 * (2.0f64).powi(-17)), "1.0000228881835938");
        // non-ties are untouched
        assert_eq!(py_repr_f32(18157.44), "18157.44");
        assert_eq!(py_repr(0.3), "0.3");
        assert_eq!(py_repr(5e-324), "5e-324");
        assert_eq!(py_repr(1.7976931348623157e308), "1.7976931348623157e+308");
    }

    #[test]
    fn percent_g() {
        assert_eq!(fmt_g(0.0), "0");
        assert_eq!(fmt_g(1.68933), "1.68933");
        assert_eq!(fmt_g(0.0508861), "0.0508861");
        assert_eq!(fmt_g(171.2912345), "171.291");
        assert_eq!(fmt_g(12.5), "12.5");
        assert_eq!(fmt_g(0.01), "0.01");
        assert_eq!(fmt_g(1234567.0), "1.23457e+06");
        assert_eq!(fmt_g(0.00001234), "1.234e-05");
        assert_eq!(fmt_g(50.0), "50");
    }
}
