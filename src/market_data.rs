//! Market data containers and the binary OHLCV ".dat" reader (format 3) used by the project.
//!
//! File layout (little endian):
//!   int32 1111111111, int32 3, double tick_size, double big_point_value,
//!   5 x (int32 length + ascii): country, exchange, symbol, description, interval_type,
//!   int32 interval_span, 2 x (int32 length + ascii): time_zone, session,
//!   then records of 6 x float64: [excel_date, open, high, low, close, volume] until EOF.
//! Timestamps: ((excel_date - 25569) * 24 * 60 * 60) rounded half-to-even, as nanoseconds since epoch.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

#[derive(Clone, Debug, Default)]
pub struct SeriesHeader {
    pub tick_size: f64,
    pub big_point_value: f64,
    pub country: String,
    pub exchange: String,
    pub symbol: String,
    pub description: String,
    pub interval_type: String,
    pub time_zone: String,
    pub session: String,
    pub interval_span: i32,
}

/// Bars (OHLC) with nanosecond timestamps.
#[derive(Clone, Debug, Default)]
pub struct BarSeries {
    pub header: SeriesHeader,
    pub ts: Vec<i64>,
    pub open: Vec<f64>,
    pub high: Vec<f64>,
    pub low: Vec<f64>,
    pub close: Vec<f64>,
}

impl BarSeries {
    #[inline]
    pub fn len(&self) -> usize {
        self.ts.len()
    }
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.ts.is_empty()
    }
}

/// What to do with the records while reading.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ReadMode {
    /// Keep every record and all of O/H/L/C.
    Full,
    /// Look-inside-bar minute data: drop records with a non-finite O/H/L/C (as the original does) and
    /// do not keep the close column (the engine only reads O/H/L).  `close` stays empty.
    MinuteOhl,
}

struct HeaderCursor<'a> {
    buf: &'a [u8],
    pos: usize,
    path: &'a str,
}

impl<'a> HeaderCursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.pos + n > self.buf.len() {
            return Err(format!("truncated header in {}", self.path));
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn i32(&mut self) -> Result<i32, String> {
        let b = self.take(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn f64(&mut self) -> Result<f64, String> {
        let b = self.take(8)?;
        let mut a = [0u8; 8];
        a.copy_from_slice(b);
        Ok(f64::from_le_bytes(a))
    }
    fn string(&mut self) -> Result<String, String> {
        if self.pos + 4 > self.buf.len() {
            return Err(format!("corrupt string header in {}", self.path));
        }
        let n = self.i32()?;
        if !(0..=4096).contains(&n) {
            return Err(format!("corrupt string header in {}", self.path));
        }
        let b = self.take(n as usize)?;
        // the files are ASCII; map bytes 1:1 so that nothing is lost on odd input
        Ok(b.iter().map(|&c| c as char).collect())
    }
}

/// Excel serial date -> nanoseconds since the Unix epoch, exactly as numpy computes it:
/// `((date - 25569) * 24 * 60 * 60).round(0).astype(int64) * 1_000_000_000`
#[inline(always)]
pub fn excel_date_to_ns(date: f64) -> i64 {
    let secs = ((((date - 25569.0) * 24.0) * 60.0) * 60.0).round_ties_even();
    (secs as i64).wrapping_mul(1_000_000_000)
}

/// Reads a whole file.  Returns an error on any format problem.
pub fn read_dat(path: &str) -> Result<BarSeries, String> {
    read_dat_mode(path, ReadMode::Full)
}

pub fn read_dat_mode(path: &str, mode: ReadMode) -> Result<BarSeries, String> {
    let mut f = File::open(path).map_err(|_| format!("cannot open {}", path))?;
    let file_len = f.metadata().map_err(|e| format!("cannot stat {}: {}", path, e))?.len();

    // The header is at most 8 + 16 + 7 * (4 + 4096) + 4 bytes; read a generous prefix once.
    let head_cap = (file_len.min(40 * 1024)) as usize;
    let mut head = vec![0u8; head_cap];
    f.read_exact(&mut head).map_err(|_| format!("truncated header in {}", path))?;
    let mut c = HeaderCursor { buf: &head, pos: 0, path };

    let mut out = BarSeries::default();
    let ones = c.i32().map_err(|_| format!("format not supported (bad marker): {}", path))?;
    let fmt = c.i32().map_err(|_| format!("format not supported (bad marker): {}", path))?;
    if ones != 1111111111 {
        return Err(format!("format not supported (bad marker): {}", path));
    }
    if fmt != 3 {
        return Err(format!("type_format not supported, expected 3: {}", path));
    }
    {
        let h = &mut out.header;
        h.tick_size = c.f64()?;
        h.big_point_value = c.f64()?;
        h.country = c.string()?;
        h.exchange = c.string()?;
        h.symbol = c.string()?;
        h.description = c.string()?;
        h.interval_type = c.string()?;
        h.interval_span = c.i32()?;
        h.time_zone = c.string()?;
        h.session = c.string()?;
    }
    let body = c.pos as u64;
    let bytes = file_len - body;
    if bytes % 48 != 0 {
        return Err(format!("record area is not a multiple of 48 bytes: {}", path));
    }
    let n = (bytes / 48) as usize;
    f.seek(SeekFrom::Start(body)).map_err(|e| format!("seek failed in {}: {}", path, e))?;

    let keep_close = mode == ReadMode::Full;
    out.ts.reserve_exact(n);
    out.open.reserve_exact(n);
    out.high.reserve_exact(n);
    out.low.reserve_exact(n);
    if keep_close {
        out.close.reserve_exact(n);
    }

    const CHUNK_RECORDS: usize = 1 << 16;
    let mut buf = vec![0u8; CHUNK_RECORDS.min(n.max(1)) * 48];
    let mut done = 0usize;
    while done < n {
        let take = CHUNK_RECORDS.min(n - done);
        let raw = &mut buf[..take * 48];
        f.read_exact(raw).map_err(|_| format!("short read in {}", path))?;
        for rec in raw.chunks_exact(48) {
            #[inline(always)]
            fn fld(rec: &[u8], k: usize) -> f64 {
                let mut a = [0u8; 8];
                a.copy_from_slice(&rec[k * 8..k * 8 + 8]);
                f64::from_le_bytes(a)
            }
            let (o, h, l, cl) = (fld(rec, 1), fld(rec, 2), fld(rec, 3), fld(rec, 4));
            if !keep_close && !(o.is_finite() && h.is_finite() && l.is_finite() && cl.is_finite()) {
                continue;
            }
            out.ts.push(excel_date_to_ns(fld(rec, 0)));
            out.open.push(o);
            out.high.push(h);
            out.low.push(l);
            if keep_close {
                out.close.push(cl);
            }
        }
        done += take;
    }
    Ok(out)
}

/// Preconditions that make the array engine equivalent to the pandas implementation (where
/// `_validate_ohlc` is a no-op): strictly increasing timestamps and finite OHLC.
pub fn require_clean(s: &BarSeries, what: &str, need_close: bool) -> Result<(), String> {
    for i in 0..s.len() {
        if i > 0 && s.ts[i] <= s.ts[i - 1] {
            return Err(format!("{}: timestamps are not strictly increasing at row {}", what, i));
        }
        if !s.open[i].is_finite() || !s.high[i].is_finite() || !s.low[i].is_finite() || (need_close && !s.close[i].is_finite()) {
            return Err(format!("{}: non-finite OHLC value at row {}", what, i));
        }
    }
    Ok(())
}
