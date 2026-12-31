import os
import sys
import html
import threading
import time
import concurrent.futures
from contextlib import contextmanager, nullcontext
from queue import SimpleQueue
from modules import shared, progress, errors, timer
from modules.logger import log


_queue_lock = threading.Lock() # internal
_queue_debug = os.environ.get('SD_QUEUE_DEBUG', None) is not None
_gpu_lock = threading.Lock() # two first calls at once would each start a gpu thread, and is_gpu_thread() would know only one of them
_gpu_executor = None
_gpu_thread = None


def _extend_anyio_worker_idle():
    # anyio evicts worker threads idle for more than 10s by default, so the next gradio call can land on a new thread
    # this can cause repeated cuDNN benchmark searches since pytorch v8 benchmark cache is thread-local
    try:
        from anyio._backends import _asyncio # pylint: disable=import-outside-toplevel
        _asyncio.WorkerThread.MAX_IDLE_TIME = max(int(_asyncio.WorkerThread.MAX_IDLE_TIME), 60)
    except Exception:
        pass


_extend_anyio_worker_idle()


class Queue:
    holder = None # id of the thread that runs the request holding the queue: the gpu thread while that request waits for a call there, None while no request holds it and between the steps of a pinned generator
    nested = 0 # times the gpu thread entered the queue inside a call of the request that holds it
    hold = threading.local() # taken, released: the stop and skip counters when this thread last took and let go of the queue, which tell the scheduler a stop of its task from a stop of a request it waited behind

    def __enter__(self):
        if is_gpu_thread() and holds_queue(): # the request that waits for this call holds the queue: waiting for it here would wait for itself
            Queue.nested += 1
            return _queue_lock
        _queue_lock.acquire()
        Queue.holder = threading.get_ident()
        shared.state.queue_requests = shared.state.interrupt_requests # a stop requested from here on is this request's: its generation steps check for one that a nested job cleared
        Queue.hold.taken, Queue.hold.released = (shared.state.interrupt_requests, shared.state.skip_requests), None
        if _queue_debug:
            fn = f'{sys._getframe(3).f_code.co_name}:{sys._getframe(2).f_code.co_name}:{sys._getframe(1).f_code.co_name}' # pylint: disable=protected-access
            log.debug(f'Queue: lock state={_queue_lock.locked()} fn={fn}')
        return _queue_lock

    def __exit__(self, exc_type, exc_val, exc_tb): # pylint: disable=unused-argument
        if is_gpu_thread() and Queue.nested > 0:
            Queue.nested -= 1
            return
        Queue.hold.released = (shared.state.interrupt_requests, shared.state.skip_requests)
        shared.state.queue_requests = None
        Queue.holder = None
        if _queue_lock.locked():
            _queue_lock.release()
        if _queue_debug:
            fn = f'{sys._getframe(3).f_code.co_name}:{sys._getframe(2).f_code.co_name}:{sys._getframe(1).f_code.co_name}' # pylint: disable=protected-access
            log.debug(f'Queue: unlock state={_queue_lock.locked()} fn={fn}')
        # no return: a truthy __exit__ suppresses the exception in flight


queue_lock = Queue() # public lock for external use


def get_lock():
    return queue_lock


def is_locked():
    return _queue_lock.locked()


def holds_queue() -> bool:
    """True in the thread that runs the request holding the queue: a job nested in that request begins as it always did."""
    return Queue.holder == threading.get_ident()


def beside_request() -> bool:
    """True while a request holds the queue and this thread is not the one running it, such as a click or an api call that does not wait for the queue: a job begun here would reset the job state of that request."""
    return _queue_lock.locked() and not holds_queue()


class SideJob:
    """Job of a call that runs outside the queue, such as a save or delete click, an extension operation or an api preprocess.
    While a request holds the queue the job state is that request's: begin and end would reset its name, counters, results and its stop, skip and error flags, so the call then writes its History entries only."""
    local = threading.local() # job: the side job of the call that runs in this thread

    def __init__(self, title: str, task_id=0, api=None):
        self.title = title
        self.timestamp = time.time()
        self.record = shared.state.record(title) if _queue_lock.locked() else None
        self.id = shared.state.begin(title, task_id=task_id, api=api) if self.record is None else self.record.id
        SideJob.local.job = self

    @classmethod
    def owns_state(cls) -> bool:
        """False while the call that runs in this thread is a side job and the job state is not its own: a request held the queue when it started, or a job has begun or ended since.
        A handler that counts its progress on the job state checks this before each write."""
        job = getattr(cls.local, 'job', None)
        return job is None or (job.record is None and shared.state.id == job.id)

    def end(self, api=None):
        if self.record is None and shared.state.id == self.id:
            shared.state.textinfo = None # info text the call wrote on its own job, such as the extension being checked: the job state keeps it when the job ends, and the progress endpoint would report it until the next job begins
        SideJob.local.job = None
        if self.record is not None:
            self.record.end()
        elif _queue_lock.locked() and shared.state.id != self.id: # a request took the queue while this job ran and has begun its own; a holder that begins no job, such as a model unload, leaves this one to end
            now = time.time()
            shared.state.history('end', self.id, title=self.title, timestamp=now, duration=round(now - self.timestamp, 3))
        else:
            shared.state.end(self.id, api=api)


_reentry = threading.local() # held: this thread holds the queue through held_queue()


@contextmanager
def held_queue():
    """Hold the queue for a call that runs to its end in this thread, such as a scheduler task: a function wrapped by wrap_queued_call that it calls, such as the onchange of a model option it sets, runs without waiting for the queue it holds.
    Not for generator handlers: Gradio runs their steps in pool threads that serve other calls in between."""
    with Queue():
        _reentry.held = True
        try:
            yield
        finally:
            _reentry.held = False


def get_gpu_executor():
    # single long-lived worker thread, so thread-local state stays warm between generations
    global _gpu_executor, _gpu_thread # pylint: disable=global-statement
    with _gpu_lock:
        if _gpu_executor is None:
            _gpu_executor = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix='SDNextGPU')
            _gpu_thread = _gpu_executor.submit(lambda: threading.current_thread()).result()
            log.debug(f'Queue: GPU thread={_gpu_thread.name}')
        return _gpu_executor


def is_gpu_thread():
    return _gpu_thread is not None and threading.current_thread() is _gpu_thread


def _run_as_holder(func, *args, **kwargs):
    # runs on the gpu thread for the request that holds the queue: jobs and queued calls nested in it are that request's own
    holder = Queue.holder
    Queue.holder = threading.get_ident()
    try:
        return func(*args, **kwargs)
    finally:
        Queue.holder = holder


def run_on_gpu_thread(func, *args, **kwargs):
    # pytorch cuDNN v8 keeps execution plans in a thread-local cache, so dispatching generations to any worker thread
    # repeats the benchmark search for every conv shape; running on one pinned thread preserves the cached plans
    if is_gpu_thread(): # already pinned, run inline to avoid nested dispatch
        return func(*args, **kwargs)
    if holds_queue():
        return get_gpu_executor().submit(_run_as_holder, func, *args, **kwargs).result()
    return get_gpu_executor().submit(func, *args, **kwargs).result() # func must not wait for the queue: the request that holds it may be waiting for the gpu thread


def run_generator_on_gpu_thread(gen):
    # pinned equivalent for generator functions: each step is resumed on the gpu thread so the cache stays warm
    if is_gpu_thread():
        yield from gen
        return
    held = holds_queue()
    with nullcontext() if held else Queue(): # taken before the gpu thread: a step that waited for the queue there would block the thread that the request holding the queue waits for
        if not held:
            Queue.holder = None # gradio runs each step in a pool thread that serves other calls in between: the request runs on the gpu thread only
        executor = get_gpu_executor()
        try:
            while True:
                value = executor.submit(_run_as_holder, next, gen, _sentinel).result()
                if value is _sentinel:
                    return
                yield value
        finally: # closed on the gpu thread too: a generator abandoned halfway ends its job there, before the queue is released
            if is_gpu_thread():
                _run_as_holder(gen.close)
            else:
                executor.submit(_run_as_holder, gen.close).result()


_sentinel = object() # default value passed to next() so generator exhaustion is detected


def wrap_queued_call(func):
    def f(*args, **kwargs):
        if getattr(_reentry, 'held', False): # called inside held_queue(): waiting for the queue would wait for itself
            return func(*args, **kwargs)
        with Queue():
            res = func(*args, **kwargs)
        return res
    f.queued = True # an option onchange wrapped this way waits for the generation queue: the options api runs such a change in the pool of queued requests
    return f


def wrap_queued_generator(func):
    """Queue a generator handler, such as a click that shows its status as it goes: the generator runs to its end in one thread that holds the queue, and its items are passed on as they come.
    A queue held across its steps would not do: Gradio runs each step in a pool thread that serves other calls in between, so the holder would be the wrong thread."""
    def f(*args, **kwargs):
        if holds_queue() or getattr(_reentry, 'held', False): # called by the request that holds the queue: waiting for it would wait for itself
            yield from func(*args, **kwargs)
            return
        items = SimpleQueue()
        def run():
            try:
                with Queue():
                    for item in func(*args, **kwargs):
                        items.put((True, item))
                items.put((False, None))
            except BaseException as e: # raised by the handler below, as the generator itself would
                items.put((False, e))
        threading.Thread(target=run, name=f'queued-{func.__name__}', daemon=True).start()
        while True:
            more, item = items.get()
            if not more:
                if item is not None:
                    raise item
                return
            yield item
    return f


def wrap_gradio_gpu_call(func, extra_outputs=None, name=None):
    name = name or func.__name__
    def f(*args, **kwargs):
        # if the first argument is a string that says "task(...)", it is treated as a job id
        if len(args) > 0 and type(args[0]) == str and args[0][0:5] == "task(" and args[0][-1] == ")":
            id_task = args[0]
            progress.add_task_to_queue(id_task)
        else:
            id_task = None
        with Queue():
            jobid = shared.state.begin(name, task_id=id_task or 0) # once the request runs: begun while it waits for the queue, the job resets the counters and the stop flag of the request that is running
            try:
                progress.start_task(id_task, job_name=name)
                res = func(*args, **kwargs)
                progress.record_results(id_task, res)
            except Exception as e:
                log.error(f"Exception: {e}")
                log.error(f"Arguments: args={str(args)[:10240]} kwargs={str(kwargs)[:10240]}")
                errors.display(e, 'gradio call')
                res = error_outputs(extra_outputs, str(e))
            finally:
                progress.finish_task(id_task)
                shared.state.end(jobid) # before the queue is released: the next request's job has not begun
        return res
    return wrap_gradio_call(f, extra_outputs=extra_outputs, add_stats=True, name=name, track_state=False)


def wrap_gradio_call(func, extra_outputs=None, add_stats=False, name=None, track_state=True):
    job_name = name if name is not None else func.__name__
    def f(*args, extra_outputs_array=extra_outputs, **kwargs):
        t = time.perf_counter()
        shared.mem_mon.reset()
        if track_state:
            if len(args) > 0 and type(args[0]) == str and args[0][0:5] == "task(" and args[0][-1] == ")":
                task_id = args[0]
            else:
                task_id = 0
            job = SideJob(job_name, task_id=task_id) # not queued: a request that is running keeps its job state
        try:
            if shared.cmd_opts.profile:
                errors.profile_stop()
                errors.profile_print('BeforeWrapGradioCall')
                errors.profile_start()
            res = func(*args, **kwargs)
            if res is None:
                msg = "No result returned from function"
                log.warning(msg)
                res = error_outputs(extra_outputs_array, msg)
            else:
                res = list(res)
            if shared.cmd_opts.profile:
                errors.profile_stop()
                errors.profile_print('AfterWrapGradioCall')
                errors.profile_start()
        except Exception as e:
            errors.display(e, 'gradio call')
            res = error_outputs(extra_outputs_array, type(e).__name__+': '+str(e))
        if track_state:
            job.end()
        if not add_stats:
            return tuple(res)
        elapsed = time.perf_counter() - t
        elapsed_m = int(elapsed // 60)
        elapsed_s = elapsed % 60
        elapsed_text = f"{elapsed_m}m {elapsed_s:.2f}s" if elapsed_m > 0 else f"{elapsed_s:.2f}s"
        summary = timer.process.summary(min_time=0.25, total=False).replace('=', ' ')
        memory = shared.mem_mon.summary()
        if isinstance(res, list) and isinstance(res[-1], str):
            res[-1] += f"<div class='performance'><p>Time: {elapsed_text} | {summary} {memory}</p></div>"
        return tuple(res)
    return f


def error_outputs(extra_outputs, message):
    """Outputs of a failed call: a fresh copy of the placeholder outputs the event was wired with, or of what a callable returns, plus the error div."""
    res = extra_outputs() if callable(extra_outputs) else extra_outputs
    res = list(res or [])
    res.append(f"<div class='error'>{html.escape(message)}</div>")
    return res
