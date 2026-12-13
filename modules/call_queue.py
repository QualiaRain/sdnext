import os
import sys
import html
import threading
import time
from contextlib import contextmanager
from queue import SimpleQueue
from modules import shared, progress, errors, timer
from modules.logger import log


_queue_lock = threading.Lock() # internal
_queue_debug = os.environ.get('SD_QUEUE_DEBUG', None) is not None


class Queue:
    holder = None # id of the thread that holds the queue, None while no request does
    hold = threading.local() # taken, released: the stop and skip counters when this thread last took and let go of the queue, which tell the scheduler a stop of its task from a stop of a request it waited behind

    def __enter__(self):
        _queue_lock.acquire()
        Queue.holder = threading.get_ident()
        shared.state.queue_requests = shared.state.interrupt_requests # a stop requested from here on is this request's: its generation steps check for one that a nested job cleared
        Queue.hold.taken, Queue.hold.released = (shared.state.interrupt_requests, shared.state.skip_requests), None
        if _queue_debug:
            fn = f'{sys._getframe(3).f_code.co_name}:{sys._getframe(2).f_code.co_name}:{sys._getframe(1).f_code.co_name}' # pylint: disable=protected-access
            log.debug(f'Queue: lock state={_queue_lock.locked()} fn={fn}')
        return _queue_lock

    def __exit__(self, exc_type, exc_val, exc_tb): # pylint: disable=unused-argument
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
            jobid = shared.state.begin(name if name is not None else func.__name__, task_id=id_task or 0) # once the request runs: begun while it waits for the queue, the job resets the counters and the stop flag of the request that is running
            progress.start_task(id_task)
            try:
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
