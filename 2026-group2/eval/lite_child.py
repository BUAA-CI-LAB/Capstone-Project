"""Isolated tool process for a DGX Spark (Linux aarch64/amd64). Fail closed."""
import ctypes as c
import errno
import os
import resource
import sys
from pathlib import Path

def protect():
    libc = c.CDLL(None, use_errno=True)
    sc = c.CDLL("libseccomp.so.2")
    def ok(rc):
        if rc < 0:
            raise OSError(c.get_errno(), "cannot restrict task process")
        return rc
    # Landlock handles all regular file operations including truncate & refer.
    if ok(libc.syscall(444, 0, 0, 1)) < 3:
        raise RuntimeError("Landlock ABI >= 3 required")
    mask = (1 << 15) - 1
    ruleset = c.c_uint64(mask)
    fd = ok(libc.syscall(444, c.byref(ruleset), 8, 0))
    class Rule(c.Structure):
        _pack_ = 1
        _fields_ = [("access",c.c_uint64),("parent",c.c_int32)]
    def allow(path, rights):
        dirfd = os.open(path, os.O_PATH | os.O_CLOEXEC)
        try:
            ok(libc.syscall(445, fd, 1, c.byref(Rule(rights,dirfd)), 0))
        finally:
            os.close(dirfd)
    for d in ("/usr/lib","/usr/share/zoneinfo",Path(sys.prefix)/"lib"):
        allow(d, (1<<2)|(1<<3))
    # The only writable tree is this task's testbed. No symlink/device creation.
    allow(".",sum(1<<i for i in (1,2,3,4,5,7,8,13,14)))
    ok(libc.prctl(38,1,0,0,0))
    ok(libc.syscall(446,fd,0))
    os.close(fd)
    sc.seccomp_init.restype=c.c_void_p
    ctx=c.c_void_p(sc.seccomp_init(0x7fff0000))
    if not ctx:
        raise RuntimeError("seccomp unavailable")
    for name in ("socket socketpair connect bind listen accept accept4 sendto sendmsg "
                 "ptrace process_vm_readv process_vm_writev pidfd_getfd pidfd_send_signal "
                 "kill tkill tgkill clone clone3 fork vfork execve execveat setsid "
                 "unshare setns mount io_uring_setup io_uring_enter open_by_handle_at "
                 "bpf perf_event_open keyctl add_key request_key").split():
        num=sc.seccomp_syscall_resolve_name(name.encode())
        if num >= 0:
            ok(sc.seccomp_rule_add(ctx, 0x50000 | errno.EPERM, num, 0))
    ok(sc.seccomp_load(ctx))
    sc.seccomp_release(ctx)
    for what,val in ((resource.RLIMIT_CPU,20),(resource.RLIMIT_AS,1200*1024**2),
                     (resource.RLIMIT_FSIZE,16*1024**2),(resource.RLIMIT_NOFILE,96),
                     (resource.RLIMIT_CORE,0)):
        resource.setrlimit(what,(val,val))

if __name__ == "__main__":
    protect()
    import mimetypes, tempfile
    mimetypes.knownfiles = []
    tempfile.tempdir = os.getcwd()
    exec(compile(sys.stdin.read(), "<office-python>", "exec"), {"__name__":"__main__"})
