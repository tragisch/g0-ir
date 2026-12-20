// Shared by the reference executable and the generated standalone programs.
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

struct Counter;
static CALLS: AtomicUsize = AtomicUsize::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);
#[global_allocator]
static ALLOC: Counter = Counter;
// SAFETY: all allocation operations forward the original pointer and layout
// to System. The counters never allocate.
unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        CALLS.fetch_add(1, Relaxed);
        BYTES.fetch_add(l.size(), Relaxed);
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, size: usize) -> *mut u8 {
        CALLS.fetch_add(1, Relaxed);
        BYTES.fetch_add(size, Relaxed);
        unsafe { System.realloc(p, l, size) }
    }
}

fn measure<T: std::fmt::Debug>(mut run: impl FnMut() -> T, warm: usize, n: usize, batch: usize) {
    let start = Instant::now();
    let first = run();
    let first_ns = start.elapsed().as_nanos();
    let probes = vec![first, run(), run(), run()];
    println!("{probes:?}");
    drop(probes);
    // Wait for the driver to validate the output probes before timing.
    let mut go = String::new();
    assert!(std::io::stdin().read_line(&mut go).unwrap() > 0);
    for _ in 0..warm {
        black_box(run());
    }
    CALLS.store(0, Relaxed);
    BYTES.store(0, Relaxed);
    black_box(run());
    let calls = CALLS.load(Relaxed);
    let bytes = BYTES.load(Relaxed);
    let mut times = Vec::with_capacity(n);
    for _ in 0..n {
        let start = Instant::now();
        for _ in 0..batch {
            black_box(run());
        }
        times.push(start.elapsed().as_nanos());
    }
    println!("{first_ns} {calls} {bytes}");
    println!("{times:?}");
}
