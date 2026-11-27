//! Bounded deferral of an existing texture when the mapping lock is busy.
//! Unlike the kernel-copy fallback, this path reads no changing mapping and
//! writes no staging bytes on contention. First or pending uploads still wait.

use std::sync::OnceLock;
use std::time::{Duration, Instant};

pub(crate) fn enabled() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_TEXTURE_DEFER") {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_DEFER").is_some_and(|v| v == "1"))
}

// Retry no later than the next frame token or 16 ms after first contention.
// Repeated refresh calls in the same frame cannot extend that deadline.
const MAX_DELAY: Duration = Duration::from_millis(16);

#[derive(Default)]
pub(super) struct Retry {
    first: Option<(u64, Instant)>,
}

#[cfg(feature = "diagnostics")]
static COUNTS: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

impl Retry {
    /// None leaves the existing upload intact. Any returned guard protects
    /// the normal read/detile path, exactly as in the blocking mode.
    pub(super) fn reading(&mut self, can_keep: bool, frame: u64) -> Option<crate::watch::Reading> {
        if let Some(reading) = crate::watch::title_memory_reading_now() {
            self.first = None;
            return Some(reading);
        }
        if self.may_defer(can_keep, frame, Instant::now()) {
            #[cfg(feature = "diagnostics")]
            COUNTS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return None;
        }
        #[cfg(feature = "diagnostics")]
        COUNTS[if can_keep { 1 } else { 2 }].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let reading = super::waited(2, crate::watch::title_memory_reading);
        self.first = None;
        Some(reading)
    }

    fn may_defer(&mut self, can_keep: bool, frame: u64, now: Instant) -> bool {
        if !can_keep {
            self.first = None;
            return false;
        }
        let (first_frame, since) = *self.first.get_or_insert((frame, now));
        frame == first_frame && now.saturating_duration_since(since) < MAX_DELAY
    }
}

#[cfg(feature = "diagnostics")]
pub(crate) fn log(frames: f64) {
    let [kept, forced, fresh] = [0, 1, 2]
        .map(|i| COUNTS[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames.max(1.0));
    let on = enabled();
    if !on && kept + forced + fresh == 0.0 {
        return;
    }
    tracing::info!(
        on,
        "bounded texture refresh (VICTORY_TEXTURE_DEFER=1), per frame: {kept:.1} kept their previous upload during remapping, {forced:.1} waited at the retry deadline, {fresh:.1} waited for first or pending contents"
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    #[test]
    fn retry_deadline_does_not_slide_and_new_contents_cannot_be_deferred() {
        let now = Instant::now();
        let mut retry = Retry::default();
        assert!(retry.may_defer(true, 7, now));
        assert!(retry.may_defer(true, 7, now + MAX_DELAY / 2));
        assert!(!retry.may_defer(true, 7, now + MAX_DELAY));
        assert!(!retry.may_defer(true, 8, now + MAX_DELAY / 2));
        assert!(!retry.may_defer(false, 7, now));
        assert!(retry.first.is_none());
    }

    #[test]
    fn existing_upload_returns_while_the_mapping_writer_still_holds() {
        let changing = crate::watch::title_memory_remapping();
        let (send, receive) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            let mut retry = Retry::default();
            let deferred = retry.reading(true, 10).is_none();
            send.send(deferred).unwrap();
        });
        let result = receive.recv_timeout(Duration::from_secs(2));
        drop(changing);
        worker.join().unwrap();
        assert!(result.unwrap(), "must not wait for the mapping writer");
    }

    #[test]
    fn a_successful_read_clears_the_old_deadline_and_excludes_remapping() {
        let mut retry = Retry {
            first: Some((1, Instant::now() - MAX_DELAY)),
        };
        let reading = retry.reading(true, 2).unwrap();
        assert!(retry.first.is_none());
        let (began, started) = mpsc::channel();
        let (done, completed) = mpsc::channel();
        let writer = std::thread::spawn(move || {
            began.send(()).unwrap();
            let _changing = crate::watch::title_memory_remapping();
            done.send(()).unwrap();
        });
        started.recv().unwrap();
        let premature = completed.recv_timeout(Duration::from_millis(20));
        drop(reading);
        if premature.is_err() {
            completed.recv_timeout(Duration::from_secs(2)).unwrap();
        }
        writer.join().unwrap();
        assert!(
            premature.is_err(),
            "normal reads must still exclude the mapping writer"
        );
    }

    #[test]
    fn first_upload_and_overdue_retry_wait_for_the_writer_then_make_progress() {
        for can_keep in [false, true] {
            let changing = crate::watch::title_memory_remapping();
            let (began, started) = mpsc::channel();
            let (done, completed) = mpsc::channel();
            let worker = std::thread::spawn(move || {
                let mut retry = Retry {
                    first: Some((10, Instant::now() - MAX_DELAY)),
                };
                began.send(()).unwrap();
                let guard = retry.reading(can_keep, 10);
                done.send((guard.is_some(), retry.first.is_none())).unwrap();
            });
            started.recv().unwrap();
            let premature = completed.recv_timeout(Duration::from_millis(20));
            let waited = premature.is_err();
            drop(changing);
            let result = match premature {
                Ok(result) => result,
                Err(_) => completed.recv_timeout(Duration::from_secs(2)).unwrap(),
            };
            worker.join().unwrap();
            assert_eq!(result, (true, true));
            assert!(waited, "must not read before the mapping change ends");
        }
    }
}
