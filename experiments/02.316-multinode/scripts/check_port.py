"""Fail fast before launching workers if the local rendezvous port is unavailable."""
import socket
import sys


def check_port(port):
    if not 1<=port<=65535:
        raise ValueError('expected a TCP port in 1..65535')
    with socket.socket(socket.AF_INET,socket.SOCK_STREAM) as tcp:
        tcp.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        tcp.bind(('',port))
        tcp.listen(1)


if __name__=='__main__':
    try:
        check_port(int(sys.argv[1]))
    except (OSError,ValueError) as exc:
        raise SystemExit(f'rendezvous port {sys.argv[1]} unavailable before worker launch: {exc}') from exc
