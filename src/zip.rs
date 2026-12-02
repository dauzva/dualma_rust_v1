//! Self-contained ZIP support (no zlib): CRC-32, a streaming DEFLATE decoder, a fast DEFLATE encoder
//! (LZ77 + fixed Huffman), a ZIP writer (with ZIP64 for entries >= 3.5 GB) and a ZIP reader.
//! Used for (a) reading the original-format slippage.xlsx and (b) archiving large run artifacts.

use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::sync::OnceLock;

// ---------------------------------------------------------------------------------------------
// CRC-32 (IEEE), slicing-by-8
// ---------------------------------------------------------------------------------------------
fn crc_tables() -> &'static [[u32; 256]; 8] {
    static T: OnceLock<Box<[[u32; 256]; 8]>> = OnceLock::new();
    T.get_or_init(|| {
        let mut t = Box::new([[0u32; 256]; 8]);
        for i in 0..256u32 {
            let mut c = i;
            for _ in 0..8 {
                c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
            }
            t[0][i as usize] = c;
        }
        for i in 0..256 {
            let mut c = t[0][i];
            for k in 1..8 {
                c = t[0][(c & 255) as usize] ^ (c >> 8);
                t[k][i] = c;
            }
        }
        t
    })
}

pub fn crc32_update(crc: u32, data: &[u8]) -> u32 {
    let t = crc_tables();
    let mut crc = !crc;
    let mut chunks = data.chunks_exact(8);
    for c in &mut chunks {
        let lo = u32::from_le_bytes([c[0], c[1], c[2], c[3]]) ^ crc;
        let hi = u32::from_le_bytes([c[4], c[5], c[6], c[7]]);
        crc = t[7][(lo & 255) as usize]
            ^ t[6][((lo >> 8) & 255) as usize]
            ^ t[5][((lo >> 16) & 255) as usize]
            ^ t[4][(lo >> 24) as usize]
            ^ t[3][(hi & 255) as usize]
            ^ t[2][((hi >> 8) & 255) as usize]
            ^ t[1][((hi >> 16) & 255) as usize]
            ^ t[0][(hi >> 24) as usize];
    }
    for &b in chunks.remainder() {
        crc = t[0][((crc ^ b as u32) & 255) as usize] ^ (crc >> 8);
    }
    !crc
}

// ---------------------------------------------------------------------------------------------
// DEFLATE decoder (RFC 1951), streaming: pulls compressed bytes through `read`, pushes output to `sink`.
// ---------------------------------------------------------------------------------------------
const OUT_CAP: usize = 1 << 20;
const WIN: usize = 32768;

const LBASE: [u16; 29] = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEXT: [u8; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DBASE: [u16; 30] =
    [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DEXT: [u8; 30] = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];

#[derive(Clone)]
struct Huff {
    count: [u16; 16],
    symbol: [u16; 320],
    /// (len << 12) | symbol, 0 = needs the slow path
    fast: [u16; 1024],
}

impl Huff {
    fn build(len: &[u8]) -> Huff {
        let mut h = Huff { count: [0; 16], symbol: [0; 320], fast: [0; 1024] };
        for &l in len {
            h.count[l as usize] += 1;
        }
        h.count[0] = 0;
        let mut offs = [0u16; 16];
        for l in 1..15 {
            offs[l + 1] = offs[l] + h.count[l];
        }
        for (i, &l) in len.iter().enumerate() {
            if l != 0 {
                h.symbol[offs[l as usize] as usize] = i as u16;
                offs[l as usize] += 1;
            }
        }
        // fast table for codes <= 10 bits (canonical codes are assigned in symbol order within a length)
        let mut code: u32 = 0;
        let mut idx = 0usize;
        for l in 1..=15u32 {
            for _ in 0..h.count[l as usize] {
                if l <= 10 {
                    let mut rev = 0u32;
                    for b in 0..l {
                        rev |= ((code >> b) & 1) << (l - 1 - b);
                    }
                    let mut f = rev;
                    while f < 1024 {
                        h.fast[f as usize] = ((l << 12) as u16) | h.symbol[idx];
                        f += 1 << l;
                    }
                }
                idx += 1;
                code += 1;
            }
            code <<= 1;
        }
        h
    }
}

pub struct Inflater<R: FnMut(&mut [u8]) -> usize, S: FnMut(&[u8])> {
    read: R,
    sink: S,
    inb: Vec<u8>,
    out: Vec<u8>,
    ipos: usize,
    ilen: usize,
    opos: usize,
    acc: u64,
    total: u64,
    nbits: u32,
    fixed: Option<Box<(Huff, Huff)>>,
}

impl<R: FnMut(&mut [u8]) -> usize, S: FnMut(&[u8])> Inflater<R, S> {
    /// `read` fills the buffer and returns the byte count (0 at end of data); `sink` receives the output.
    pub fn new(read: R, sink: S) -> Self {
        Inflater { read, sink, inb: vec![0u8; 1 << 16], out: vec![0u8; OUT_CAP + WIN], ipos: 0, ilen: 0, opos: 0, acc: 0, total: 0, nbits: 0, fixed: None }
    }

    pub fn run(&mut self) -> Result<(), String> {
        let mut last = false;
        while !last {
            last = self.bits(1)? != 0;
            match self.bits(2)? {
                0 => self.stored()?,
                1 => self.fixed_block()?,
                2 => self.dynamic_block()?,
                _ => return Err("inflate: invalid block type".to_string()),
            }
        }
        self.flush_all();
        Ok(())
    }

    /// Decodes a piece of a deflate stream that starts on a block boundary: blocks are read until the
    /// input is exhausted (or a final block is seen).  Used to check independently compressed pieces.
    pub fn run_segment(&mut self) -> Result<(), String> {
        loop {
            if self.nbits == 0 {
                self.refill();
                if self.nbits == 0 {
                    break;
                }
            }
            let last = self.bits(1)? != 0;
            match self.bits(2)? {
                0 => self.stored()?,
                1 => self.fixed_block()?,
                2 => self.dynamic_block()?,
                _ => return Err("inflate: invalid block type".to_string()),
            }
            if last {
                break;
            }
        }
        self.flush_all();
        Ok(())
    }

    pub fn total_out(&self) -> u64 {
        self.total
    }

    // --- input bits
    fn refill(&mut self) {
        while self.nbits <= 56 {
            if self.ipos == self.ilen {
                self.ilen = (self.read)(&mut self.inb);
                self.ipos = 0;
                if self.ilen == 0 {
                    break;
                }
            }
            self.acc |= (self.inb[self.ipos] as u64) << self.nbits;
            self.ipos += 1;
            self.nbits += 8;
        }
    }

    #[inline]
    fn bits(&mut self, n: u32) -> Result<u32, String> {
        if n == 0 {
            return Ok(0);
        }
        if self.nbits < n {
            self.refill();
            if self.nbits < n {
                return Err("inflate: unexpected end of data".to_string());
            }
        }
        let v = (self.acc & ((1u64 << n) - 1)) as u32;
        self.acc >>= n;
        self.nbits -= n;
        Ok(v)
    }

    #[inline]
    fn decode(&mut self, h: &Huff) -> Result<u32, String> {
        if self.nbits < 15 {
            self.refill();
        }
        let e = h.fast[(self.acc & 1023) as usize];
        if e != 0 {
            let l = (e >> 12) as u32;
            if l > self.nbits {
                return Err("inflate: unexpected end of data".to_string());
            }
            self.acc >>= l;
            self.nbits -= l;
            return Ok((e & 0xFFF) as u32);
        }
        let (mut code, mut first, mut index) = (0i32, 0i32, 0i32);
        for l in 1..=15 {
            code |= self.bits(1)? as i32;
            let cnt = h.count[l] as i32;
            if code - cnt < first {
                return Ok(h.symbol[(index + (code - first)) as usize] as u32);
            }
            index += cnt;
            first += cnt;
            first <<= 1;
            code <<= 1;
        }
        Err("inflate: bad huffman code".to_string())
    }

    // --- output
    #[inline]
    fn put(&mut self, b: u8) {
        // make room *before* writing: a match copy may have filled the buffer to the last byte
        // (the C++ original checked after writing here and could write one byte past the buffer)
        if self.opos >= OUT_CAP + WIN {
            self.shift();
        }
        self.out[self.opos] = b;
        self.opos += 1;
    }

    /// emit everything except the last 32K (the match window), which moves to the front
    fn shift(&mut self) {
        let keep = WIN.min(self.opos);
        let emit = self.opos - keep;
        if emit > 0 {
            (self.sink)(&self.out[..emit]);
            self.total += emit as u64;
        }
        self.out.copy_within(emit..emit + keep, 0);
        self.opos = keep;
    }

    fn flush_all(&mut self) {
        if self.opos > 0 {
            (self.sink)(&self.out[..self.opos]);
            self.total += self.opos as u64;
            self.opos = 0;
        }
    }

    fn stored(&mut self) -> Result<(), String> {
        let drop = self.nbits & 7;
        self.acc >>= drop;
        self.nbits -= drop;
        let len = self.bits(16)?;
        let nlen = self.bits(16)?;
        if (len ^ 0xFFFF) != nlen {
            return Err("inflate: stored block length mismatch".to_string());
        }
        for _ in 0..len {
            let b = self.bits(8)? as u8;
            self.put(b);
        }
        Ok(())
    }

    fn codes(&mut self, lit: &Huff, dist: &Huff) -> Result<(), String> {
        loop {
            let mut sym = self.decode(lit)?;
            if sym < 256 {
                self.put(sym as u8);
                continue;
            }
            if sym == 256 {
                return Ok(());
            }
            sym -= 257;
            if sym >= 29 {
                return Err("inflate: bad length symbol".to_string());
            }
            let len = LBASE[sym as usize] as usize + self.bits(LEXT[sym as usize] as u32)? as usize;
            let ds = self.decode(dist)?;
            if ds >= 30 {
                return Err("inflate: bad distance symbol".to_string());
            }
            let d = DBASE[ds as usize] as usize + self.bits(DEXT[ds as usize] as u32)? as usize;
            if d > self.opos {
                return Err("inflate: distance too far back".to_string());
            }
            for _ in 0..len {
                if self.opos >= OUT_CAP + WIN {
                    self.shift();
                }
                self.out[self.opos] = self.out[self.opos - d];
                self.opos += 1;
            }
        }
    }

    fn fixed_block(&mut self) -> Result<(), String> {
        let tables = match self.fixed.take() {
            Some(t) => t,
            None => {
                let mut l = [0u8; 288];
                for (i, v) in l.iter_mut().enumerate() {
                    *v = if i < 144 {
                        8
                    } else if i < 256 {
                        9
                    } else if i < 280 {
                        7
                    } else {
                        8
                    };
                }
                Box::new((Huff::build(&l), Huff::build(&[5u8; 30])))
            }
        };
        let r = self.codes(&tables.0, &tables.1);
        self.fixed = Some(tables);
        r
    }

    fn dynamic_block(&mut self) -> Result<(), String> {
        const ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
        let nlen = self.bits(5)? as usize + 257;
        let ndist = self.bits(5)? as usize + 1;
        let ncode = self.bits(4)? as usize + 4;
        if nlen > 286 || ndist > 30 {
            return Err("inflate: bad counts".to_string());
        }
        let mut lengths = [0u8; 19];
        for &o in ORDER.iter().take(ncode) {
            lengths[o] = self.bits(3)? as u8;
        }
        let lencode = Huff::build(&lengths);
        let mut idx = 0usize;
        let mut all = [0u8; 320];
        while idx < nlen + ndist {
            let sym = self.decode(&lencode)?;
            if sym < 16 {
                all[idx] = sym as u8;
                idx += 1;
            } else {
                let mut val = 0u8;
                let rep;
                if sym == 16 {
                    if idx == 0 {
                        return Err("inflate: no previous length".to_string());
                    }
                    val = all[idx - 1];
                    rep = 3 + self.bits(2)? as usize;
                } else if sym == 17 {
                    rep = 3 + self.bits(3)? as usize;
                } else {
                    rep = 11 + self.bits(7)? as usize;
                }
                if idx + rep > nlen + ndist {
                    return Err("inflate: too many lengths".to_string());
                }
                for _ in 0..rep {
                    all[idx] = val;
                    idx += 1;
                }
            }
        }
        let lit = Huff::build(&all[..nlen]);
        let dist = Huff::build(&all[nlen..nlen + ndist]);
        self.codes(&lit, &dist)
    }
}

// ---------------------------------------------------------------------------------------------
// DEFLATE encoder: greedy LZ77 (one hash candidate) + fixed Huffman codes, streaming in chunks.
// ---------------------------------------------------------------------------------------------
pub struct Deflater<O: FnMut(&[u8])> {
    out: O,
    head: Vec<i32>,
    buf: Vec<u8>,
    hist: Vec<u8>,
    obuf: Vec<u8>,
    lit_code: [u32; 288],
    lit_len: [u8; 288],
    acc: u64,
    nacc: u32,
}

impl<O: FnMut(&[u8])> Deflater<O> {
    pub fn new(out: O) -> Self {
        let mut lit_code = [0u32; 288];
        let mut lit_len = [0u8; 288];
        for i in 0..288u32 {
            let (code, len) = if i < 144 {
                (0x30 + i, 8)
            } else if i < 256 {
                (0x190 + (i - 144), 9)
            } else if i < 280 {
                (i - 256, 7)
            } else {
                (0xC0 + (i - 280), 8)
            };
            let mut rev = 0u32;
            for b in 0..len {
                rev |= ((code >> b) & 1) << (len - 1 - b);
            }
            lit_code[i as usize] = rev;
            lit_len[i as usize] = len as u8;
        }
        Deflater { out, head: vec![-1; 1 << 16], buf: Vec::new(), hist: Vec::new(), obuf: Vec::with_capacity((1 << 20) + 64), lit_code, lit_len, acc: 0, nacc: 0 }
    }

    #[inline(always)]
    fn hash(p: &[u8]) -> usize {
        let v = u32::from_le_bytes([p[0], p[1], p[2], p[3]]);
        (v.wrapping_mul(2654435761) >> 16) as usize
    }

    #[inline(always)]
    fn put(&mut self, v: u32, nbits: u32) {
        self.acc |= (v as u64) << self.nacc;
        self.nacc += nbits;
        while self.nacc >= 8 {
            self.obuf.push((self.acc & 255) as u8);
            self.acc >>= 8;
            self.nacc -= 8;
        }
    }

    fn flush_bits(&mut self) {
        if self.nacc > 0 {
            self.obuf.push((self.acc & 255) as u8);
            self.acc = 0;
            self.nacc = 0;
        }
    }

    fn flush_out(&mut self) {
        if !self.obuf.is_empty() {
            (self.out)(&self.obuf);
            self.obuf.clear();
        }
    }

    #[inline(always)]
    fn emit_lit_code(&mut self, sym: usize) {
        self.put(self.lit_code[sym], self.lit_len[sym] as u32);
    }

    fn emit_match(&mut self, len: u32, dist: u32) {
        let mut li = 28;
        while LBASE[li] as u32 > len {
            li -= 1;
        }
        self.emit_lit_code(257 + li);
        if LEXT[li] != 0 {
            self.put(len - LBASE[li] as u32, LEXT[li] as u32);
        }
        let mut di = 29;
        while DBASE[di] as u32 > dist {
            di -= 1;
        }
        let mut rev = 0u32;
        for b in 0..5 {
            rev |= ((di as u32 >> b) & 1) << (4 - b);
        }
        self.put(rev, 5);
        if DEXT[di] != 0 {
            self.put(dist - DBASE[di] as u32, DEXT[di] as u32);
        }
    }

    /// Ends the output on a byte boundary without ending the stream: an empty stored block (the classic
    /// "sync flush").  Pieces compressed independently this way can simply be concatenated.
    pub fn sync_flush(&mut self) {
        self.put(0, 1); // not the final block
        self.put(0, 2); // stored
        self.flush_bits();
        self.obuf.extend_from_slice(&[0x00, 0x00, 0xFF, 0xFF]); // LEN = 0, NLEN = !0
        self.flush_out();
    }

    /// Feed a chunk (<= 1 MiB recommended).  `last` must be true for the final chunk (and only then).
    pub fn write(&mut self, data: &[u8], last: bool) {
        self.buf.clear();
        self.buf.extend_from_slice(&self.hist);
        let base = self.buf.len();
        self.buf.extend_from_slice(data);
        for h in self.head.iter_mut() {
            *h = -1;
        }
        let buf = std::mem::take(&mut self.buf);
        if base >= 4 {
            for p in 0..=base - 4 {
                self.head[Self::hash(&buf[p..])] = p as i32;
            }
        }
        self.put(last as u32, 1);
        self.put(1, 2); // fixed Huffman
        let end = buf.len();
        let mut p = base;
        while p < end {
            let mut best_len = 0usize;
            let mut best_dist = 0usize;
            if p + 4 <= end {
                let h = Self::hash(&buf[p..]);
                let cand = self.head[h];
                self.head[h] = p as i32;
                if cand >= 0 && p - cand as usize <= 32768 && (cand as usize) < p {
                    let cand = cand as usize;
                    let maxl = 258.min(end - p);
                    let mut l = 0;
                    while l < maxl && buf[cand + l] == buf[p + l] {
                        l += 1;
                    }
                    if l >= 4 {
                        best_len = l;
                        best_dist = p - cand;
                    }
                }
            }
            if best_len > 0 {
                self.emit_match(best_len as u32, best_dist as u32);
                let mut q = p + 1;
                while q < p + best_len && q + 4 <= end {
                    self.head[Self::hash(&buf[q..])] = q as i32;
                    q += 1;
                }
                p += best_len;
            } else {
                self.emit_lit_code(buf[p] as usize);
                p += 1;
            }
            if self.obuf.len() >= (1 << 20) {
                self.flush_out();
            }
        }
        self.emit_lit_code(256); // end of block
        if last {
            self.flush_bits();
        }
        self.flush_out();
        let keep = 32768.min(buf.len());
        self.hist.clear();
        self.hist.extend_from_slice(&buf[buf.len() - keep..]);
        self.buf = buf;
    }
}

// ---------------------------------------------------------------------------------------------
// ZIP writer: one file -> archive with a single DEFLATE entry (ZIP64 when the input is >= 3.5 GB).
// ---------------------------------------------------------------------------------------------
struct CountingWriter<W: Write> {
    w: W,
    pos: u64,
    err: Option<std::io::Error>,
}

impl<W: Write> CountingWriter<W> {
    fn bytes(&mut self, b: &[u8]) {
        if self.err.is_none() {
            if let Err(e) = self.w.write_all(b) {
                self.err = Some(e);
            }
        }
        self.pos += b.len() as u64;
    }
    fn u16(&mut self, v: u16) {
        self.bytes(&v.to_le_bytes());
    }
    fn u32(&mut self, v: u32) {
        self.bytes(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.bytes(&v.to_le_bytes());
    }
}

pub fn write_zip_single(zip_path: &str, entry_name: &str, src_path: &str) -> Result<(), String> {
    let mut input = File::open(src_path).map_err(|_| format!("cannot read {}", src_path))?;
    let usize_ = input.metadata().map_err(|e| format!("cannot stat {}: {}", src_path, e))?.len();
    let z64 = usize_ >= 3_500_000_000;
    let file = File::create(zip_path).map_err(|_| format!("cannot write {}", zip_path))?;
    let mut o = CountingWriter { w: BufWriter::with_capacity(1 << 20, file), pos: 0, err: None };
    let ver: u16 = if z64 { 45 } else { 20 };
    let flags: u16 = 0x0008; // sizes/crc follow in a data descriptor
    let name = entry_name.as_bytes();
    // local header
    o.u32(0x04034b50);
    o.u16(ver);
    o.u16(flags);
    o.u16(8);
    o.u16(0);
    o.u16(0x21); // time 00:00:00, date 1980-01-01
    o.u32(0);
    o.u32(if z64 { 0xFFFF_FFFF } else { 0 });
    o.u32(if z64 { 0xFFFF_FFFF } else { 0 });
    o.u16(name.len() as u16);
    o.u16(if z64 { 20 } else { 0 });
    o.bytes(name);
    if z64 {
        o.u16(1);
        o.u16(16);
        o.u64(0);
        o.u64(0);
    }
    let data_start = o.pos;
    let mut crc = 0u32;
    {
        let mut df = Deflater::new(|p: &[u8]| o.bytes(p));
        let mut chunk = vec![0u8; 1 << 20];
        let mut done = 0u64;
        if usize_ == 0 {
            df.write(&[], true);
        }
        while done < usize_ {
            let take = (chunk.len() as u64).min(usize_ - done) as usize;
            input.read_exact(&mut chunk[..take]).map_err(|_| format!("short read while archiving {}", src_path))?;
            crc = crc32_update(crc, &chunk[..take]);
            done += take as u64;
            df.write(&chunk[..take], done == usize_);
        }
    }
    let csize = o.pos - data_start;
    // data descriptor
    o.u32(0x08074b50);
    o.u32(crc);
    if z64 {
        o.u64(csize);
        o.u64(usize_);
    } else {
        o.u32(csize as u32);
        o.u32(usize_ as u32);
    }
    // central directory
    let cd_start = o.pos;
    o.u32(0x02014b50);
    o.u16(ver);
    o.u16(ver);
    o.u16(flags);
    o.u16(8);
    o.u16(0);
    o.u16(0x21);
    o.u32(crc);
    o.u32(if z64 { 0xFFFF_FFFF } else { csize as u32 });
    o.u32(if z64 { 0xFFFF_FFFF } else { usize_ as u32 });
    o.u16(name.len() as u16);
    o.u16(if z64 { 20 } else { 0 });
    o.u16(0);
    o.u16(0);
    o.u16(0);
    o.u32(0);
    o.u32(0);
    o.bytes(name);
    if z64 {
        o.u16(1);
        o.u16(16);
        o.u64(usize_);
        o.u64(csize);
    }
    let cd_size = o.pos - cd_start;
    if z64 {
        let z64_eocd = o.pos;
        o.u32(0x06064b50);
        o.u64(44);
        o.u16(45);
        o.u16(45);
        o.u32(0);
        o.u32(0);
        o.u64(1);
        o.u64(1);
        o.u64(cd_size);
        o.u64(cd_start);
        o.u32(0x07064b50);
        o.u32(0);
        o.u64(z64_eocd);
        o.u32(1);
    }
    o.u32(0x06054b50);
    o.u16(0);
    o.u16(0);
    o.u16(1);
    o.u16(1);
    o.u32(if z64 { 0xFFFF_FFFF } else { cd_size as u32 });
    o.u32(if z64 { 0xFFFF_FFFF } else { cd_start as u32 });
    o.u16(0);
    if o.err.is_none() {
        if let Err(e) = o.w.flush() {
            o.err = Some(e);
        }
    }
    match o.err {
        Some(_) => Err(format!("write failed: {}", zip_path)),
        None => Ok(()),
    }
}

// ---------------------------------------------------------------------------------------------
// ZIP reader
// ---------------------------------------------------------------------------------------------
#[derive(Clone, Debug, Default)]
pub struct Entry {
    pub name: String,
    pub method: u16,
    pub crc: u32,
    pub csize: u64,
    pub usize_: u64,
    pub local_offset: u64,
}

fn rd_u16(p: &[u8]) -> u16 {
    u16::from_le_bytes([p[0], p[1]])
}
fn rd_u32(p: &[u8]) -> u32 {
    u32::from_le_bytes([p[0], p[1], p[2], p[3]])
}
fn rd_u64(p: &[u8]) -> u64 {
    let mut a = [0u8; 8];
    a.copy_from_slice(&p[..8]);
    u64::from_le_bytes(a)
}

pub fn list_entries(path: &str) -> Result<Vec<Entry>, String> {
    let mut f = File::open(path).map_err(|_| format!("cannot open {}", path))?;
    let fsize = f.metadata().map_err(|e| format!("cannot stat {}: {}", path, e))?.len();
    let scan = fsize.min(65557) as usize;
    let mut tail = vec![0u8; scan];
    f.seek(SeekFrom::Start(fsize - scan as u64)).map_err(|e| e.to_string())?;
    f.read_exact(&mut tail).map_err(|e| e.to_string())?;
    let mut e: Option<usize> = None;
    if scan >= 22 {
        for i in (0..=scan - 22).rev() {
            if rd_u32(&tail[i..]) == 0x06054b50 {
                e = Some(i);
                break;
            }
        }
    }
    let e = e.ok_or_else(|| format!("not a zip file (no end-of-central-directory): {}", path))?;
    let eo = &tail[e..];
    let mut n_entries = rd_u16(&eo[10..]) as u64;
    let mut cd_size = rd_u32(&eo[12..]) as u64;
    let mut cd_off = rd_u32(&eo[16..]) as u64;
    if n_entries == 0xFFFF || cd_size == 0xFFFF_FFFF || cd_off == 0xFFFF_FFFF {
        // ZIP64: the locator sits 20 bytes before the EOCD
        if e < 20 {
            return Err("corrupt zip64 locator".to_string());
        }
        let loc = &tail[e - 20..];
        if rd_u32(loc) != 0x07064b50 {
            return Err("missing zip64 locator".to_string());
        }
        let z64_off = rd_u64(&loc[8..]);
        let mut rec = [0u8; 56];
        f.seek(SeekFrom::Start(z64_off)).map_err(|e| e.to_string())?;
        f.read_exact(&mut rec).map_err(|_| "corrupt zip64 end record".to_string())?;
        if rd_u32(&rec) != 0x06064b50 {
            return Err("corrupt zip64 end record".to_string());
        }
        n_entries = rd_u64(&rec[32..]);
        cd_size = rd_u64(&rec[40..]);
        cd_off = rd_u64(&rec[48..]);
    }
    let mut cd = vec![0u8; cd_size as usize];
    f.seek(SeekFrom::Start(cd_off)).map_err(|e| e.to_string())?;
    f.read_exact(&mut cd).map_err(|_| format!("cannot read central directory of {}", path))?;
    let mut out = Vec::new();
    let mut p = 0usize;
    for _ in 0..n_entries {
        if p + 46 > cd.len() || rd_u32(&cd[p..]) != 0x02014b50 {
            return Err("corrupt central directory".to_string());
        }
        let mut en = Entry {
            method: rd_u16(&cd[p + 10..]),
            crc: rd_u32(&cd[p + 16..]),
            csize: rd_u32(&cd[p + 20..]) as u64,
            usize_: rd_u32(&cd[p + 24..]) as u64,
            local_offset: rd_u32(&cd[p + 42..]) as u64,
            name: String::new(),
        };
        let nl = rd_u16(&cd[p + 28..]) as usize;
        let xl = rd_u16(&cd[p + 30..]) as usize;
        let cl = rd_u16(&cd[p + 32..]) as usize;
        if p + 46 + nl + xl > cd.len() {
            return Err("corrupt central directory".to_string());
        }
        en.name = String::from_utf8_lossy(&cd[p + 46..p + 46 + nl]).into_owned();
        let mut x = p + 46 + nl;
        let xend = x + xl;
        while x + 4 <= xend {
            let id = rd_u16(&cd[x..]);
            let sz = rd_u16(&cd[x + 2..]) as usize;
            if id == 1 {
                let mut q = x + 4;
                if en.usize_ == 0xFFFF_FFFF {
                    en.usize_ = rd_u64(&cd[q..]);
                    q += 8;
                }
                if en.csize == 0xFFFF_FFFF {
                    en.csize = rd_u64(&cd[q..]);
                    q += 8;
                }
                if en.local_offset == 0xFFFF_FFFF {
                    en.local_offset = rd_u64(&cd[q..]);
                }
            }
            x += 4 + sz;
        }
        out.push(en);
        p += 46 + nl + xl + cl;
    }
    Ok(out)
}

/// Streams an entry's uncompressed bytes into `sink`; verifies CRC-32 and size.
pub fn extract_entry(path: &str, en: &Entry, mut sink: impl FnMut(&[u8])) -> Result<(), String> {
    let mut f = File::open(path).map_err(|_| format!("cannot open {}", path))?;
    let mut lh = [0u8; 30];
    f.seek(SeekFrom::Start(en.local_offset)).map_err(|e| e.to_string())?;
    f.read_exact(&mut lh).map_err(|_| format!("corrupt local header in {}", path))?;
    if rd_u32(&lh) != 0x04034b50 {
        return Err(format!("corrupt local header in {}", path));
    }
    let nl = rd_u16(&lh[26..]) as u64;
    let xl = rd_u16(&lh[28..]) as u64;
    f.seek(SeekFrom::Start(en.local_offset + 30 + nl + xl)).map_err(|e| e.to_string())?;
    let mut crc = 0u32;
    let mut total = 0u64;
    let mut left = en.csize;
    let mut tap = |p: &[u8]| {
        crc = crc32_update(crc, p);
        total += p.len() as u64;
        sink(p);
    };
    let mut rd = |p: &mut [u8]| -> usize {
        let take = (p.len() as u64).min(left) as usize;
        if take == 0 {
            return 0;
        }
        let mut got = 0;
        while got < take {
            match f.read(&mut p[got..take]) {
                Ok(0) => break,
                Ok(k) => got += k,
                Err(_) => break,
            }
        }
        left -= got as u64;
        got
    };
    match en.method {
        0 => {
            let mut buf = vec![0u8; 1 << 16];
            loop {
                let n = rd(&mut buf);
                if n == 0 {
                    break;
                }
                tap(&buf[..n]);
            }
        }
        8 => {
            let mut inf = Inflater::new(&mut rd, &mut tap);
            inf.run()?;
        }
        m => return Err(format!("unsupported zip compression method {}", m)),
    }
    if total != en.usize_ {
        return Err(format!("zip entry size mismatch: {}", en.name));
    }
    if crc != en.crc {
        return Err(format!("zip entry CRC mismatch: {}", en.name));
    }
    Ok(())
}

pub fn read_entry_bytes(path: &str, name: &str) -> Result<Vec<u8>, String> {
    for en in list_entries(path)? {
        if en.name == name {
            let mut s = Vec::with_capacity(en.usize_ as usize);
            extract_entry(path, &en, |p| s.extend_from_slice(p))?;
            return Ok(s);
        }
    }
    Err(format!("entry '{}' not found in {}", name, path))
}

pub fn has_entry(path: &str, name: &str) -> Result<bool, String> {
    Ok(list_entries(path)?.iter().any(|en| en.name == name))
}
