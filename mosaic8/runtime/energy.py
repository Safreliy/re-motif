"""Estimate gross board energy from nvidia-smi sampling, including all work during the window."""
import csv
import json
import argparse
from datetime import datetime,timezone,timedelta
from pathlib import Path


def integrate(data,start,end):
    area=width=0.
    gaps=[]
    for (a,wa),(b,wb) in zip(data,data[1:]):
        x,y=max(a,start),min(b,end)
        if x>=y or b<=a: continue
        gaps.append(b-a)
        power=wa+(wb-wa)*((x-a)+(y-a))/(2*(b-a))
        area+=power*(y-x)
        width+=y-x
    if width<end-start-.01 or not gaps or max(gaps)>7:
        raise ValueError('window incomplete or telemetry gap')
    return dict(joules=area,watts=area/width,seconds=width,max_gap=max(gaps),intervals=len(gaps))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('jobs',nargs='+')
    parser.add_argument('--utc-offset',type=int,default=3)
    args=parser.parse_args()
    zone=timezone(timedelta(hours=args.utc_offset))
    samples=[]
    for row in csv.reader(Path('power.csv').read_text().splitlines()):
        if len(row)!=5 or row[3].strip()=='N/A': continue
        t=datetime.strptime(row[0],'%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=zone)
        samples.append((t.timestamp(),float(row[3])))
    events=list(map(json.loads,Path('events.jsonl').read_text().splitlines()))
    for j in args.jobs:
        begin,finish=[e for e in events if e.get('job')==j]
        result=integrate(samples,begin['time'],finish['time'])
        print(json.dumps(dict(job=j,start=begin['time'],end=finish['time'],offset=args.utc_offset,
                              command=begin['args'],exit_code=finish['result'],**result)))

if __name__=='__main__': main()
