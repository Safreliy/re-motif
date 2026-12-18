"""Optional Windows process-memory snapshots. No subprocess, no background polling."""
import ctypes as C
import os


def reduce_samples(samples,pid):
    # pid_<pid>_luid_<...>_phys_<...>. Aggregate only the current process.
    names = [name for name in samples if name.startswith(f'pid_{pid}_')]
    if not names:
        return None
    return sum(samples[name] for name in names)


def snapshot():
    if os.name!='nt':
        return None
    try:
        return _query()
    except (OSError,ValueError,AttributeError) as exc:
        return dict(unavailable=type(exc).__name__,status=str(exc)[:96])


def _query():
    pdh = C.WinDLL('pdh.dll',winmode=0x800)  # LOAD_LIBRARY_SEARCH_SYSTEM32
    u32, ptr, text = C.c_uint32,C.c_void_p,C.c_wchar_p
    class Value(C.Structure):
        _fields_ = [('status',u32),('value',C.c_int64)]
    class Item(C.Structure):
        _fields_ = [('name',text),('formatted',Value)]

    def bind(name,*args):
        fn = getattr(pdh,name)
        fn.argtypes = args
        fn.restype = u32
        return fn

    def check(status):
        if status:
            raise ValueError(f'PDH {status:#010x}')

    query = ptr()
    open_query = bind('PdhOpenQueryW',text,C.c_size_t,C.POINTER(ptr))
    add = bind('PdhAddEnglishCounterW',ptr,text,C.c_size_t,C.POINTER(ptr))
    collect = bind('PdhCollectQueryData',ptr)
    fetch = bind('PdhGetFormattedCounterArrayW',ptr,u32,C.POINTER(u32),C.POINTER(u32),ptr)
    close = bind('PdhCloseQuery',ptr)
    check(open_query(None,0,C.byref(query)))
    try:
        handles = {}
        for kind in ('Dedicated','Shared'):
            counter = ptr()
            path = rf'\GPU Process Memory(*)\{kind} Usage'
            check(add(query,path,0,C.byref(counter)))
            handles[kind.lower()] = counter
        check(collect(query))
        out = {}
        for key,handle in handles.items():
            size,count = u32(),u32()
            fmt = 0x400  # PDH_FMT_LARGE
            status = fetch(handle,fmt,C.byref(size),C.byref(count),None)
            if status!=0x800007D2:  # PDH_MORE_DATA
                check(status)
            if not 0<size.value<=16*1024*1024:
                raise ValueError('PDH unexpected size')
            buf = C.create_string_buffer(size.value)
            check(fetch(handle,fmt,C.byref(size),C.byref(count),buf))
            if count.value*C.sizeof(Item)>len(buf):
                raise ValueError('PDH unexpected count')
            items = (Item*count.value).from_buffer(buf)
            samples = {v.name:v.formatted.value for v in items
                       if v.name and v.formatted.status in (0,1)}
            out[key] = reduce_samples(samples,os.getpid())
        return out
    finally:
        close(query)
