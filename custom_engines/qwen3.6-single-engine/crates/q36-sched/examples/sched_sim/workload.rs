//! Workload binary written by `sim/export_mini.py` (mini subset or the full dataset), seeded RNG, conversation
//! instances.

use std::io::Read;

pub struct Turn {
    pub reuse: u32,
    pub delay: f32,
    pub slot_s: f32,
    pub osl: Vec<u32>,
    pub delta: Vec<u32>,
}

pub struct Conv {
    /// 0 coding, 1 workflow.
    pub domain: u32,
    pub salt: (usize, usize),
    pub turns: Vec<Turn>,
}

pub struct Workload {
    pub convs: Vec<Conv>,
    pub salts: Vec<Vec<u32>>,
}

pub fn load(path: &str) -> Workload {
    let mut buf = Vec::new();
    std::fs::File::open(path)
        .expect("open workload")
        .read_to_end(&mut buf)
        .unwrap();
    assert_eq!(&buf[..4], b"Q36W");
    let mut off = 4;
    let mut u = |n: usize| -> Vec<u32> {
        let v = buf[off..off + 4 * n]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        off += 4 * n;
        v
    };
    let n_conv = u(1)[0];
    let mut convs = Vec::new();
    for _ in 0..n_conv {
        let h = u(4);
        let mut turns = Vec::new();
        for _ in 0..h[3] {
            let t = u(4);
            let n_osl = u(1)[0] as usize;
            let osl = u(n_osl);
            let n_delta = u(1)[0] as usize;
            let delta = u(n_delta);
            turns.push(Turn {
                reuse: t[0],
                delay: f32::from_bits(t[2]),
                slot_s: f32::from_bits(t[3]),
                osl,
                delta,
            });
        }
        convs.push(Conv {
            domain: h[0],
            salt: (h[1] as usize, h[2] as usize),
            turns,
        });
    }
    let n_salts = u(1)[0];
    let salts = (0..n_salts)
        .map(|_| {
            let n = u(1)[0] as usize;
            u(n)
        })
        .collect();
    Workload { convs, salts }
}

pub struct Rng(pub u64);
impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    pub fn f64(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// Conversation instance: prompt of its current turn.
pub struct Inst {
    pub conv: usize,
    pub repeat: usize,
    pub turn: usize,
    pub prompt: Vec<u32>,
}

impl Inst {
    /// Advances `prompt` to turn `self.turn`; returns the effective reuse (0 for turn 0).
    pub fn build(&mut self, w: &Workload) -> u32 {
        let c = &w.convs[self.conv];
        let (s, e) = c.salt;
        let salt = &w.salts[self.repeat];
        let t = &c.turns[self.turn];
        if self.turn == 0 {
            self.prompt = t.delta[..s].to_vec();
            self.prompt.extend_from_slice(salt);
            self.prompt.extend_from_slice(&t.delta[e..]);
            0
        } else {
            let shift = salt.len() as i64 - (e - s) as i64;
            let reuse = (t.reuse as i64 + shift) as usize;
            assert!(reuse <= self.prompt.len());
            self.prompt.truncate(reuse);
            self.prompt.extend_from_slice(&t.delta);
            reuse as u32
        }
    }
}
