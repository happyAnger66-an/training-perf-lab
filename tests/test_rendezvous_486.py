"""验证本地 rendezvous 检查只尝试监听指定端口，且先于远程启动。"""
from pathlib import Path
from runpy import run_path
import socket
import unittest

ROOT=Path(__file__).resolve().parents[1]/'experiments/02.316-multinode/scripts'
check_port=run_path(str(ROOT/'check_port.py'))['check_port']


class TestRendezvous(unittest.TestCase):
    def test_conflict(self):
        # 本机临时监听模拟另一个服务，探测不能干扰服务，关闭后可以复用端口
        with socket.socket() as active:
            active.bind(('127.0.0.1',0))
            active.listen(1)
            port=active.getsockname()[1]
            with self.assertRaises(OSError):
                check_port(port)
            self.assertEqual(active.getsockopt(socket.SOL_SOCKET,socket.SO_ACCEPTCONN),1)
        check_port(port)
        check_port(port)

    def test_range(self):
        # 0 会让系统随机分配端口，不能充当固定端口
        for port in (-1,0,65536):
            with self.assertRaises(ValueError):
                check_port(port)

    def test_before_dispatch(self):
        # 失败发生在 master 取得独占锁之后、创建目录和启动 worker 之前
        body=(ROOT/'launch.sh').read_text()
        i=body.index('python3 "$here/check_port.py" "$port"')
        self.assertLess(body.index('flock -w 130 9'),i)
        self.assertLess(i,body.index('mkdir "$out"'))
        self.assertLess(i,body.index('ssh -o ConnectTimeout'))
