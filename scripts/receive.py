"""Only the three named incoming files. Append after rechecking the offset and prefix."""
import fcntl,sys,hashlib,os
from audit import sizes,root
def main():
    mode,name,*args=sys.argv[1:]
    if name not in sizes or mode not in ("status","append"):raise ValueError('bad request')
    p=root/name
    assert root.resolve()==__import__('pathlib').Path('/root/duty/MineLab/data/incoming') and not p.is_symlink()
    with p.open("rb" if mode=="status" else "a+b") as f:
        fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        h=hashlib.sha256()
        f.seek(0)
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
        offset=f.tell()
        if mode=="status":
            print(offset,h.hexdigest())
            return
        assert int(args[0])==offset and h.hexdigest()==args[1]
        todo=sizes[name]-offset
        assert todo>=0
        while todo:
            block=sys.stdin.buffer.read(min(todo,1<<20))
            if not block:break
            f.write(block)
            todo-=len(block)
            h.update(block)
        f.flush()
        os.fsync(f.fileno())
        print(f.tell(),h.hexdigest())
        assert todo==0 and f.tell()==sizes[name]
if __name__=='__main__':main()
