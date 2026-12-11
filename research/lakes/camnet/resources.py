"""Keep a long fog-study run from taking the laptop down: adapt to what is free now, and never lose finished work.

Why (user, 2026-12-10): the laptop has 15.7 GB shared with other sessions; a look-up pass that asked for several GB made
it crawl and killed two background pulls. Every heavy script in this folder starts with `R.start(...)` and then uses:
  R.start(name, need_gb)   below-normal priority; one heavy fog job at a time (a lock file with the holder's process
                           id; a second job waits for the first); waits until need_gb of memory is free (at most
                           wait_min minutes, then goes on in small chunks); sets the thread count from the idle cores
  R.threads()              threads to use now: about 60% of the cores idle at this moment, at least 1, never all
  R.rows(bytes_per_row)    how many rows of a pass fit in a share of the memory free now (chunk size)
  R.guard()                call between chunks/epochs: if free memory has fallen under the floor, pause until it
                           recovers (other programs get the memory back; the run continues later); re-reads the threads
  R.Checkpoint(study, signature)   finished pieces saved to data/local/camnet/cache/<study>/<hash of signature>/ as
                           they are made (atomic writes), so a rerun of the same command picks up where it stopped.
                           The signature must hold everything the piece depends on (sample counts, options): a
                           different signature is a different folder, so stale pieces are never reused.
Limits in GB can be set by environment: FOG_MEM_FLOOR (default 0.8, pause below), FOG_MEM_SHARE (default 0.25 of free
memory per pass). The cache is not backed up (data/local/.gitignore); delete it freely.
"""
import gc, hashlib, json, os, time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
CACHE = os.path.join(ROOT, "data", "local", "camnet", "cache")
FLOOR = float(os.environ.get("FOG_MEM_FLOOR", 0.8)); SHARE = float(os.environ.get("FOG_MEM_SHARE", 0.25))
_state = dict(threads=None, lock=None, log=print)

try:
    import psutil
except ImportError:                                                 # without psutil: fixed, cautious settings
    psutil = None


def free_gb():
    return psutil.virtual_memory().available / 1e9 if psutil else 2.0


def threads(sample=0.3):
    n = os.cpu_count() or 4
    if psutil is None:
        return max(1, n // 2)
    idle = n * (1 - psutil.cpu_percent(interval=sample) / 100.0) + (_state["threads"] or 0)      # our own threads count as available to us
    return int(min(max(1, round(0.6 * idle)), max(1, n - 2)))


def apply_threads():
    n = threads(); _state["threads"] = n
    try:
        import torch
        torch.set_num_threads(n)
    except Exception:                                               # noqa: BLE001  (torch absent or busy: the trees' limit below still applies)
        pass
    try:
        from threadpoolctl import threadpool_limits
        _state["limit"] = threadpool_limits(limits=n)               # OpenMP/BLAS pools: scikit-learn's boosted trees, numpy
    except Exception:                                               # noqa: BLE001
        pass
    return n


def rows(bytes_per_row, lo=16, hi=4096, share=None):
    """Rows per chunk so that one chunk takes `share` of the memory free now."""
    return int(min(hi, max(lo, (share or SHARE) * free_gb() * 1e9 / max(bytes_per_row, 1))))


def guard(pause_max_min=20):
    """Pause while free memory is under the floor; returns the free GB when it goes on."""
    g = free_gb()
    if g < FLOOR:
        gc.collect(); t0 = time.time(); _state["log"]("  [resources] %.1f GB free, under the %.1f GB floor: pausing" % (g, FLOOR))
        while free_gb() < 1.5 * FLOOR and time.time() - t0 < pause_max_min * 60:
            time.sleep(15)
        g = free_gb(); _state["log"]("  [resources] going on with %.1f GB free after %.0f s" % (g, time.time() - t0))
        apply_threads()
    return g


def _alive(pid):
    try:
        return psutil.pid_exists(pid) if psutil else False
    except Exception:                                               # noqa: BLE001
        return False


def start(name, need_gb=2.0, wait_min=30, log=print):
    """Call once at the top of a heavy run."""
    _state["log"] = log; os.makedirs(CACHE, exist_ok=True); lock = os.path.join(CACHE, "heavy.lock"); t0 = time.time(); told = False
    if psutil:
        try:
            psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
        except Exception:                                           # noqa: BLE001
            pass
    while True:                                                     # one heavy fog job at a time
        try:
            other = json.load(open(lock)) if os.path.exists(lock) else None
        except Exception:                                           # noqa: BLE001
            other = None
        if not other or other.get("pid") == os.getpid() or not _alive(other.get("pid", -1)):
            break
        if not told:
            log("  [resources] waiting for the heavy job '%s' (process %s) to finish" % (other.get("name"), other.get("pid"))); told = True
        time.sleep(30)
    json.dump(dict(pid=os.getpid(), name=name, since=time.strftime("%Y-%m-%d %H:%M")), open(lock, "w")); _state["lock"] = lock
    import atexit
    atexit.register(lambda: os.path.exists(lock) and json.load(open(lock)).get("pid") == os.getpid() and os.remove(lock))
    while free_gb() < need_gb and time.time() - t0 < wait_min * 60:
        if not told:
            log("  [resources] %.1f GB free, %.1f wanted: waiting up to %d min" % (free_gb(), need_gb, wait_min)); told = True
        time.sleep(20)
    n = apply_threads()
    log("  [resources] %s: %.1f GB free (%.1f wanted), %d threads, below-normal priority" % (name, free_gb(), need_gb, n))
    return free_gb()


class Checkpoint:
    """Finished pieces of a run, by key. Arrays as .npy, anything else as .json."""

    def __init__(self, study, signature):
        s = json.dumps(signature, sort_keys=True, default=str)
        self.dir = os.path.join(CACHE, study, hashlib.sha1(s.encode()).hexdigest()[:12]); os.makedirs(self.dir, exist_ok=True)
        open(os.path.join(self.dir, "signature.json"), "w").write(s)

    def _p(self, key, ext):
        return os.path.join(self.dir, "".join(c if c.isalnum() or c in "-_." else "_" for c in key) + ext)

    def has(self, key):
        return os.path.exists(self._p(key, ".npy")) or os.path.exists(self._p(key, ".json"))

    def load(self, key):
        return np.load(self._p(key, ".npy")) if os.path.exists(self._p(key, ".npy")) else json.load(open(self._p(key, ".json")))

    def save(self, key, value):
        if isinstance(value, np.ndarray):
            tmp = self._p(key, ".tmp.npy"); np.save(tmp, value); os.replace(tmp, self._p(key, ".npy"))
        else:
            tmp = self._p(key, ".tmp.json"); json.dump(value, open(tmp, "w")); os.replace(tmp, self._p(key, ".json"))
        return value

    def get(self, key, fn, log=None):
        """The saved piece, or fn() computed now and saved."""
        if self.has(key):
            (log or _state["log"])("  [cache] %s: from an earlier run" % key)
            return self.load(key)
        return self.save(key, fn())
