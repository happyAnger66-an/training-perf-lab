"""Count transport labels and warnings without copying IPs, ranks' logs or process IDs."""
import csv
from pathlib import Path
import sys


def counts(folder):
    result = dict(cumem=0,network=0,other=0,serialization_warnings=0)
    logs = list(folder.glob('n0-*.log'))
    if not logs:
        raise ValueError('missing NCCL logs')
    for log in logs:
        with log.open(errors='replace') as stream:
            for line in stream:
                if 'Channel ' not in line or ' via ' not in line:
                    continue
                route = line.split(' via ')[-1].split()[0]
                key = 'cumem' if route=='P2P/CUMEM' else 'network' if route.startswith('NET/') else 'other'
                result[key] += 1
    with (folder/'0.log').open(errors='replace') as f:
        result['serialization_warnings'] = sum('unbatched P2P' in line for line in f)
    return result


if __name__=='__main__':
    rows = [dict(trial=t,**counts(Path(sys.argv[1])/t/'private')) for t in 'AB']
    writer = csv.DictWriter(sys.stdout,list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
