//! Windows wait objects feed the queue's normal ports. Each wait is armed
//! again after its callback runs, so a signaled manual-reset event can
//! repeat without filling an undispatched port with duplicate callbacks.

use std::collections::HashMap;
use std::ffi::c_void;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::ptr::{null, null_mut};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, Weak};

use windows_sys::Win32::Foundation::{
    DUPLICATE_SAME_ACCESS, DuplicateHandle, GetLastError, HANDLE, WAIT_OBJECT_0,
};
use windows_sys::Win32::System::Threading::{
    CloseThreadpoolWait, CreateThreadpoolWait, DisassociateCurrentThreadFromCallback,
    GetCurrentProcess, PTP_CALLBACK_INSTANCE, PTP_WAIT, SetThreadpoolWait,
    WaitForThreadpoolWaitCallbacks,
};

use super::{
    COMPLETION, Callback, CallbackTask, E_ABORT, E_INVALIDARG, HRESULT, Mode, NEXT_TOKEN, Queue,
    S_OK, Task, lock, queue,
};

#[derive(Default)]
pub(super) struct Waiters(Mutex<HashMap<u64, Arc<Waiter>>>);

impl Waiters {
    pub(super) fn stop_all(&self, retire: bool) {
        for waiter in lock(&self.0).values() {
            waiter.disarm(retire);
        }
    }

    pub(super) fn cancel_pending(&self, port: u32) {
        // Termination also cancels registrations that have not signaled.
        // A canceled callback may unregister itself or another waiter.
        let waiters: Vec<_> = lock(&self.0)
            .values()
            .filter(|waiter| waiter.port == port)
            .cloned()
            .collect();
        for waiter in waiters {
            waiter.run(true);
        }
        lock(&self.0).retain(|_, waiter| waiter.port != port);
    }
}

impl Drop for Waiters {
    fn drop(&mut self) {
        self.stop_all(true);
    }
}

#[derive(Default)]
struct State {
    native: Option<NativeWait>,
    callback: CallbackState,
}

struct NativeWait {
    wait: PTP_WAIT,
    handle: OwnedHandle,
    context: *mut Weak<Waiter>,
}

// SAFETY: the context owns a boxed Weak, which can be moved between threads.
// Only the Windows wait callback reads it, and Drop drains those readers.
unsafe impl Send for NativeWait {}

impl Drop for NativeWait {
    fn drop(&mut self) {
        // SAFETY: this owns the wait and its context. Drain the callbacks
        // that can still access the context before freeing it and the handle.
        unsafe {
            SetThreadpoolWait(self.wait, null_mut(), null());
            WaitForThreadpoolWaitCallbacks(self.wait, 1);
            CloseThreadpoolWait(self.wait);
            drop(Box::from_raw(self.context));
        }
    }
}

#[derive(Default, PartialEq, Eq)]
enum CallbackState {
    #[default]
    Ready,
    Running,
    Retired,
}

pub(super) struct Waiter {
    queue: Weak<Queue>,
    port: u32,
    callback: CallbackTask,
    state: Mutex<State>,
}

impl Waiter {
    fn new(
        queue: &Arc<Queue>,
        port: u32,
        handle: HANDLE,
        callback: CallbackTask,
    ) -> Result<Arc<Self>, HRESULT> {
        let mut duplicate = null_mut();
        // SAFETY: duplicate the caller's handle into this process. The
        // wait owns the duplicate so shutdown can race the original's close.
        let duplicated = unsafe {
            let process = GetCurrentProcess();
            DuplicateHandle(
                process,
                handle,
                process,
                &mut duplicate,
                0,
                0,
                DUPLICATE_SAME_ACCESS,
            )
        };
        if duplicated == 0 {
            return Err(last_error());
        }
        // SAFETY: DuplicateHandle returned a new owned handle.
        let duplicate = unsafe { OwnedHandle::from_raw_handle(duplicate) };
        let waiter = Arc::new(Self {
            queue: Arc::downgrade(queue),
            port,
            callback,
            state: Mutex::default(),
        });
        let context = Box::into_raw(Box::new(Arc::downgrade(&waiter)));
        // SAFETY: the boxed context stays alive until NativeWait drains
        // callbacks, and creating the wait does not arm it.
        let wait = unsafe { CreateThreadpoolWait(Some(signaled), context.cast(), null()) };
        if wait == 0 {
            let error = last_error();
            // SAFETY: no wait was created to read the context.
            unsafe { drop(Box::from_raw(context)) };
            return Err(error);
        }
        lock(&waiter.state).native = Some(NativeWait {
            wait,
            handle: duplicate,
            context,
        });
        Ok(waiter)
    }

    fn arm(&self) {
        Self::arm_locked(&lock(&self.state));
    }

    fn arm_locked(state: &State) {
        if let Some(native) = &state.native {
            // SAFETY: the lock prevents closing the wait or its handle.
            unsafe { SetThreadpoolWait(native.wait, native.handle.as_raw_handle(), null()) };
        }
    }

    fn disarm(&self, retire: bool) {
        let native = {
            let mut state = lock(&self.state);
            if retire {
                state.callback = CallbackState::Retired;
            }
            state.native.take()
        };
        drop(native);
    }

    pub(super) fn belongs_to(&self, queue: &Arc<Queue>) -> bool {
        self.queue.as_ptr() == Arc::as_ptr(queue)
    }

    pub(super) fn run(&self, canceled: bool) {
        let Some(queue) = self.queue.upgrade() else {
            return;
        };
        let canceled = {
            let mut state = lock(&self.state);
            if state.callback != CallbackState::Ready {
                return;
            }
            let canceled = canceled || queue.terminated.load(Ordering::Acquire);
            state.callback = if canceled {
                CallbackState::Retired
            } else {
                CallbackState::Running
            };
            canceled
        };
        self.callback.run(canceled);
        if !canceled {
            let mut state = lock(&self.state);
            if state.callback == CallbackState::Running {
                state.callback = CallbackState::Ready;
                Self::arm_locked(&state);
            }
        }
    }

    fn enqueue(self: &Arc<Self>) {
        let Some(queue) = self.queue.upgrade() else {
            return;
        };
        let port = &queue.ports[self.port as usize];
        let task = Task::Waiter(self.clone());
        if port.mode == Mode::Immediate {
            if queue.terminated.load(Ordering::Acquire) {
                return;
            }
            port.submit(task);
        } else {
            // Hold the state lock until queued, so termination disarms the
            // wait either before submission or before draining this task.
            let state = lock(&self.state);
            if state.native.is_none() || queue.terminated.load(Ordering::Acquire) {
                return;
            }
            port.submit(task);
        }
        queue.notify_monitors(self.port);
    }
}

unsafe extern "system" fn signaled(
    instance: PTP_CALLBACK_INSTANCE,
    context: *mut c_void,
    _wait: PTP_WAIT,
    result: u32,
) {
    if result != WAIT_OBJECT_0 {
        return;
    }
    // SAFETY: the native wait still owns the boxed Weak until this
    // callback either returns or disassociates itself.
    let Some(waiter) = (unsafe { &*context.cast::<Weak<Waiter>>() }).upgrade() else {
        return;
    };
    // SAFETY: we now own a reference and no longer access the boxed context.
    // Immediate callbacks and queue monitors can unregister this wait.
    unsafe { DisassociateCurrentThreadFromCallback(instance) };
    waiter.enqueue();
}

fn last_error() -> HRESULT {
    // SAFETY: read the calling thread's last error from the failed Win32 call.
    (0x8007_0000 | (unsafe { GetLastError() } & 0xffff)) as HRESULT
}

pub(super) fn register(
    handle: *const Queue,
    port: u32,
    event: HANDLE,
    context: *mut c_void,
    callback: Option<Callback>,
    token: *mut u64,
) -> HRESULT {
    let (Some(queue), Some(callback)) = (queue(handle), callback) else {
        return E_INVALIDARG;
    };
    if port > COMPLETION || event.is_null() || token.is_null() {
        return E_INVALIDARG;
    }
    let mut waiters = lock(&queue.waiters.0);
    if queue.terminated.load(Ordering::Acquire) {
        return E_ABORT;
    }
    let waiter = match Waiter::new(&queue, port, event, CallbackTask::new(context, callback)) {
        Ok(waiter) => waiter,
        Err(error) => return error,
    };
    let id = NEXT_TOKEN.fetch_add(1, Ordering::Relaxed);
    waiters.insert(id, waiter.clone());
    // SAFETY: the title passed a non-null token output. Publish it before a
    // signaled handle can trigger a callback that unregisters itself.
    unsafe { token.write(id) };
    waiter.arm();
    S_OK
}

pub(super) fn unregister(handle: *const Queue, token: u64) {
    let Some(queue) = queue(handle) else {
        return;
    };
    let waiter = lock(&queue.waiters.0).remove(&token);
    if let Some(waiter) = waiter {
        waiter.disarm(true);
        // A callback already dispatched may finish. Remove anything still
        // on a manual or serialized port before it can be dispatched.
        lock(&queue.ports[waiter.port as usize].tasks)
            .retain(|task| !matches!(task, Task::Waiter(queued) if Arc::ptr_eq(queued, &waiter)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modules::xasync::{
        OBJECT, This, WORK, XTaskQueueCloseHandle, XTaskQueueCreate, XTaskQueueCreateComposite,
        XTaskQueueDispatch, XTaskQueueGetPort, XTaskQueueTerminate,
    };
    use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize};
    use std::sync::mpsc;
    use std::time::Duration;
    use windows_sys::Win32::System::Threading::{CreateEventW, SetEvent, WaitForSingleObject};

    struct TestQueue(*const Queue);

    impl TestQueue {
        fn new(work: Mode, completion: Mode) -> Self {
            let mut queue = null();
            assert_eq!(
                XTaskQueueCreate(work as u32, completion as u32, &mut queue),
                S_OK
            );
            Self(queue)
        }
    }

    impl Drop for TestQueue {
        fn drop(&mut self) {
            XTaskQueueCloseHandle(self.0);
        }
    }

    fn event(manual: bool, signaled: bool) -> OwnedHandle {
        // SAFETY: an unnamed event without security attributes.
        let handle = unsafe { CreateEventW(null(), manual.into(), signaled.into(), null()) };
        assert!(!handle.is_null());
        // SAFETY: CreateEventW returned a new owned handle.
        unsafe { OwnedHandle::from_raw_handle(handle) }
    }

    fn signal(event: &OwnedHandle) {
        // SAFETY: the test owns this event.
        assert_ne!(unsafe { SetEvent(event.as_raw_handle()) }, 0);
    }

    extern "system" fn count(context: *mut c_void, canceled: bool) {
        // SAFETY: the tests dispatch these manual callbacks while the counter lives.
        let counter = unsafe { &*context.cast::<AtomicU32>() };
        counter.fetch_add(if canceled { 100 } else { 1 }, Ordering::Relaxed);
    }

    fn await_pending(handle: *const Queue, port: u32) {
        let queue = queue(handle).unwrap();
        let port = &queue.ports[port as usize];
        let tasks = port
            .ready
            .wait_timeout_while(lock(&port.tasks), Duration::from_secs(2), |tasks| {
                tasks.is_empty()
            })
            .unwrap();
        assert!(!tasks.0.is_empty(), "signaled wait was never queued");
    }

    #[test]
    fn waiter_slots_dispatch_and_rearm_the_selected_port() {
        type Register = extern "system" fn(
            This,
            *const Queue,
            u32,
            HANDLE,
            *mut c_void,
            Option<Callback>,
            *mut u64,
        ) -> HRESULT;
        type Unregister = extern "system" fn(This, *const Queue, u64);
        let register = super::super::super::xgameruntime::method::<Register>(&OBJECT, 0xa0);
        let unregister = super::super::super::xgameruntime::method::<Unregister>(&OBJECT, 0xa8);
        let count_out = AtomicU32::new(0);
        let context = (&raw const count_out).cast_mut().cast();
        let event = event(false, false);
        let q = TestQueue::new(Mode::Manual, Mode::Manual);
        let mut token = 0;
        assert_eq!(
            register(
                &OBJECT,
                q.0,
                COMPLETION,
                event.as_raw_handle(),
                context,
                Some(count),
                &mut token
            ),
            S_OK
        );
        assert_ne!(token, 0);
        for expected in 1..=2 {
            signal(&event);
            assert!(!XTaskQueueDispatch(q.0, WORK, 0));
            assert!(XTaskQueueDispatch(q.0, COMPLETION, 2_000));
            assert_eq!(count_out.load(Ordering::Relaxed), expected);
        }
        signal(&event);
        await_pending(q.0, COMPLETION);
        unregister(&OBJECT, q.0, token);
        assert!(!XTaskQueueDispatch(q.0, COMPLETION, 0));
        signal(&event);
        // SAFETY: the caller still owns the event, which has no active waiter.
        assert_eq!(
            unsafe { WaitForSingleObject(event.as_raw_handle(), 0) },
            WAIT_OBJECT_0
        );
        assert_eq!(count_out.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn manual_reset_waits_repeat_and_only_the_owning_queue_terminates_them() {
        let count_out = AtomicU32::new(0);
        let context = (&raw const count_out).cast_mut().cast();
        let unsignaled_count = AtomicU32::new(0);
        let unsignaled = event(false, false);
        let event = event(true, true);
        let q = TestQueue::new(Mode::Manual, Mode::Manual);
        let (mut work, mut completion) = (null(), null());
        assert_eq!(XTaskQueueGetPort(q.0, WORK, &mut work), S_OK);
        assert_eq!(XTaskQueueGetPort(q.0, COMPLETION, &mut completion), S_OK);
        let mut shared = TestQueue(null());
        assert_eq!(
            XTaskQueueCreateComposite(work, completion, &mut shared.0),
            S_OK
        );
        let mut token = 0;
        assert_eq!(
            register(
                q.0,
                WORK,
                event.as_raw_handle(),
                context,
                Some(count),
                &mut token
            ),
            S_OK
        );
        assert_eq!(
            register(
                q.0,
                COMPLETION,
                unsignaled.as_raw_handle(),
                (&raw const unsignaled_count).cast_mut().cast(),
                Some(count),
                &mut token
            ),
            S_OK
        );
        await_pending(q.0, WORK);
        assert_eq!(XTaskQueueTerminate(shared.0, true, null_mut(), None), S_OK);
        assert_eq!(count_out.load(Ordering::Relaxed), 0);
        assert_eq!(unsignaled_count.load(Ordering::Relaxed), 0);
        for expected in 1..=2 {
            assert!(XTaskQueueDispatch(q.0, WORK, 2_000));
            assert_eq!(count_out.load(Ordering::Relaxed), expected);
        }
        await_pending(q.0, WORK);
        assert_eq!(XTaskQueueTerminate(q.0, true, null_mut(), None), S_OK);
        assert_eq!(count_out.load(Ordering::Relaxed), 102);
        assert_eq!(unsignaled_count.load(Ordering::Relaxed), 100);
        assert!(!XTaskQueueDispatch(q.0, WORK, 0));
        assert_eq!(
            register(
                q.0,
                WORK,
                event.as_raw_handle(),
                context,
                Some(count),
                &mut token
            ),
            E_ABORT
        );
    }

    #[test]
    fn closing_the_last_queue_handle_disarms_its_wait() {
        let count_out = AtomicU32::new(0);
        let event = event(false, false);
        let q = TestQueue::new(Mode::Manual, Mode::Manual);
        let mut token = 0;
        assert_eq!(
            register(
                q.0,
                WORK,
                event.as_raw_handle(),
                (&raw const count_out).cast_mut().cast(),
                Some(count),
                &mut token
            ),
            S_OK
        );
        drop(q);
        signal(&event);
        // SAFETY: the test owns the event and can consume the next signal.
        assert_eq!(
            unsafe { WaitForSingleObject(event.as_raw_handle(), 0) },
            WAIT_OBJECT_0
        );
        assert_eq!(count_out.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn an_immediate_waiter_can_unregister_itself() {
        static QUEUE: AtomicUsize = AtomicUsize::new(0);
        static TOKEN: AtomicU64 = AtomicU64::new(0);
        static DONE: Mutex<Option<mpsc::Sender<bool>>> = Mutex::new(None);
        extern "system" fn once(_: *mut c_void, canceled: bool) {
            unregister(
                QUEUE.load(Ordering::Acquire) as *const Queue,
                TOKEN.load(Ordering::Acquire),
            );
            if let Some(done) = lock(&DONE).take() {
                let _ = done.send(canceled);
            }
        }
        let (send, received) = mpsc::channel();
        *lock(&DONE) = Some(send);
        let event = event(false, false);
        let q = TestQueue::new(Mode::Immediate, Mode::Manual);
        let mut token = 0;
        assert_eq!(
            register(
                q.0,
                WORK,
                event.as_raw_handle(),
                null_mut(),
                Some(once),
                &mut token
            ),
            S_OK
        );
        QUEUE.store(q.0 as usize, Ordering::Release);
        TOKEN.store(token, Ordering::Release);
        signal(&event);
        assert_eq!(received.recv_timeout(Duration::from_secs(2)), Ok(false));
        signal(&event);
        // SAFETY: the caller still owns the event after unregistering.
        assert_eq!(
            unsafe { WaitForSingleObject(event.as_raw_handle(), 0) },
            WAIT_OBJECT_0
        );
    }
}
