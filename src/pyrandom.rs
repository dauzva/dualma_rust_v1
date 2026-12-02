//! Bit-exact replica of CPython's `random.Random` (MT19937 + `init_by_array` seeding + the derived
//! methods the optimizer uses: random, getrandbits, _randbelow, uniform, randint, choice).
//! Every draw is folded into a blake2b fingerprint with the same byte layout as the Python harness
//! (`reference_ga.HashedRandom`), so the *stochastic stream* itself can be compared across runtimes.

use crate::blake2b::Blake2b16;

const N: usize = 624;
const M: usize = 397;

pub struct PyRandom {
    mt: [u32; N],
    mti: usize,
    hashing: bool,
    h: Blake2b16,
    n_random: u64,
    n_bits: u64,
}

impl PyRandom {
    pub fn new(seed: u64) -> Self {
        Self::with_hashing(seed, true)
    }

    pub fn with_hashing(seed: u64, hashing: bool) -> Self {
        let mut r = PyRandom { mt: [0u32; N], mti: N + 1, hashing, h: Blake2b16::new(), n_random: 0, n_bits: 0 };
        r.seed_int(seed);
        r
    }

    /// `random.Random.random()`
    pub fn random(&mut self) -> f64 {
        let a = self.genrand() >> 5;
        let b = self.genrand() >> 6;
        let v = (a as f64 * 67108864.0 + b as f64) * (1.0 / 9007199254740992.0);
        if self.hashing {
            self.h.update(&v.to_le_bytes());
        }
        self.n_random += 1;
        v
    }

    /// `random.Random.getrandbits(k)`, 1 <= k <= 32
    pub fn getrandbits(&mut self, k: u32) -> u32 {
        let v = self.genrand() >> (32 - k);
        if self.hashing {
            let mut rec = [0u8; 9];
            rec[0] = k as u8;
            rec[1..9].copy_from_slice(&(v as u64).to_le_bytes());
            self.h.update(&rec);
        }
        self.n_bits += 1;
        v
    }

    /// `random.Random._randbelow(n)` (getrandbits flavour), n >= 1
    pub fn randbelow(&mut self, n: u32) -> u32 {
        let k = 32 - n.leading_zeros(); // n.bit_length()
        let mut r = self.getrandbits(k);
        while r >= n {
            r = self.getrandbits(k);
        }
        r
    }

    pub fn uniform(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.random()
    }

    pub fn randint(&mut self, a: i64, b: i64) -> i64 {
        a + self.randbelow((b - a + 1) as u32) as i64
    }

    pub fn choice_index(&mut self, n: u32) -> u32 {
        self.randbelow(n)
    }

    pub fn fingerprint(&self) -> String {
        format!("{}:{}:{}", self.h.hexdigest(), self.n_random, self.n_bits)
    }

    fn init_genrand(&mut self, s: u32) {
        self.mt[0] = s;
        for i in 1..N {
            let p = self.mt[i - 1];
            self.mt[i] = 1812433253u32.wrapping_mul(p ^ (p >> 30)).wrapping_add(i as u32);
        }
        self.mti = N;
    }

    /// `random.seed(<non-negative int>)`
    fn seed_int(&mut self, n: u64) {
        let key = [(n & 0xffff_ffff) as u32, (n >> 32) as u32];
        let len: usize = if key[1] != 0 { 2 } else { 1 };
        self.init_genrand(19650218);
        let mut i = 1usize;
        let mut j = 0usize;
        let mut k = N.max(len);
        while k > 0 {
            let p = self.mt[i - 1];
            self.mt[i] = (self.mt[i] ^ (p ^ (p >> 30)).wrapping_mul(1664525)).wrapping_add(key[j]).wrapping_add(j as u32);
            i += 1;
            j += 1;
            if i >= N {
                self.mt[0] = self.mt[N - 1];
                i = 1;
            }
            if j >= len {
                j = 0;
            }
            k -= 1;
        }
        k = N - 1;
        while k > 0 {
            let p = self.mt[i - 1];
            self.mt[i] = (self.mt[i] ^ (p ^ (p >> 30)).wrapping_mul(1566083941)).wrapping_sub(i as u32);
            i += 1;
            if i >= N {
                self.mt[0] = self.mt[N - 1];
                i = 1;
            }
            k -= 1;
        }
        self.mt[0] = 0x8000_0000;
        self.mti = N;
    }

    fn genrand(&mut self) -> u32 {
        const MAG01: [u32; 2] = [0, 0x9908_b0df];
        if self.mti >= N {
            let mt = &mut self.mt;
            for kk in 0..N - M {
                let y = (mt[kk] & 0x8000_0000) | (mt[kk + 1] & 0x7fff_ffff);
                mt[kk] = mt[kk + M] ^ (y >> 1) ^ MAG01[(y & 1) as usize];
            }
            for kk in N - M..N - 1 {
                let y = (mt[kk] & 0x8000_0000) | (mt[kk + 1] & 0x7fff_ffff);
                mt[kk] = mt[kk + M - N] ^ (y >> 1) ^ MAG01[(y & 1) as usize];
            }
            let y = (mt[N - 1] & 0x8000_0000) | (mt[0] & 0x7fff_ffff);
            mt[N - 1] = mt[M - 1] ^ (y >> 1) ^ MAG01[(y & 1) as usize];
            self.mti = 0;
        }
        let mut y = self.mt[self.mti];
        self.mti += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^= y >> 18;
        y
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_cpython_seed_42() {
        // python: r = random.Random(42); r.random() x3; r.getrandbits(5); r.randint(-7, 7); ...
        let mut r = PyRandom::new(42);
        assert_eq!(r.random(), 0.6394267984578837);
        assert_eq!(r.random(), 0.025010755222666936);
        assert_eq!(r.random(), 0.27502931836911926);
        assert_eq!(r.getrandbits(5), 7);
        assert_eq!(r.randint(-7, 7), -5);
        assert_eq!(r.choice_index(500), 377);
        assert_eq!(r.uniform(0.5, 5.0), 0.9612282927717837);
    }
}
