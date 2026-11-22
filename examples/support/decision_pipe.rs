//! Incremental binary clause stream to the bundled CaDiCaL C++ decision API.
use std::io::{BufWriter, Read, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
pub struct DecisionPipe {
    child: Child,
    input: Option<BufWriter<ChildStdin>>,
    values: Vec<u8>,
    pub decisions: u64,
}
impl DecisionPipe {
    pub fn new() -> eyre::Result<Self> {
        let path = std::env::var_os("VOXEL_DECISIONS").ok_or_else(|| {
            eyre::eyre!("use python3 tools/alu_display/whole_voxel_sat.py OUTPUT")
        })?;
        let mut child = Command::new(path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        let input = Some(BufWriter::with_capacity(
            1024 * 1024,
            child.stdin.take().unwrap(),
        ));
        Ok(Self {
            child,
            input,
            values: vec![],
            decisions: 0,
        })
    }
    pub fn int(&mut self, x: i32) {
        self.input
            .as_mut()
            .unwrap()
            .write_all(&x.to_ne_bytes())
            .expect("SAT pipe");
    }
    pub fn configure(&mut self, n: i32, hints: &[i32]) {
        self.int(i32::MIN);
        self.int(n);
        for &h in hints {
            self.int(h);
        }
        self.int(0);
        self.values.resize(n as usize / 8 + 1, 0);
    }
    pub fn solve(&mut self) -> eyre::Result<bool> {
        self.input.as_mut().unwrap().flush()?;
        let out = self.child.stdout.as_mut().unwrap();
        let mut status = [0; 4];
        out.read_exact(&mut status)?;
        match i32::from_ne_bytes(status) {
            10 => {
                out.read_exact(&mut self.values)?;
                let mut count = [0; 8];
                out.read_exact(&mut count)?;
                self.decisions = u64::from_ne_bytes(count);
                Ok(true)
            }
            20 => Ok(false),
            other => eyre::bail!("solver status {other}"),
        }
    }
    pub fn on(&self, lit: i32) -> bool {
        let i = lit.unsigned_abs() as usize;
        (self.values[i / 8] & (1 << (i % 8)) != 0) == (lit > 0)
    }
}
impl Drop for DecisionPipe {
    fn drop(&mut self) {
        drop(self.input.take());
        let _ = self.child.wait();
    }
}
