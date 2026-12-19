"""NVML telemetry, timestamped on the same monotonic clock as CUDA windows."""
import time
import json
import threading


class Monitor:
    def __init__(self, index, path):
        import pynvml as nv
        nv.nvmlInit()
        self.nv = nv
        self.h = nv.nvmlDeviceGetHandleByIndex(index)
        self.path = path
        self.owner = None
        self.done = threading.Event()
        self.error = None

    def read(self, key, *args, optional=False):
        try:
            return getattr(self.nv, "nvmlDeviceGet"+key)(self.h, *args)
        except (self.nv.NVMLError, AttributeError):
            if optional:
                return None
            raise

    def pids(self):
        return {p.pid for p in self.read("ComputeRunningProcesses")}

    def info(self):
        n = self.nv
        return dict(power_limit_mw=self.read("PowerManagementLimit", optional=True),
                    enforced_mw=self.read("EnforcedPowerLimit", optional=True),
                    default_mw=self.read("PowerManagementDefaultLimit", optional=True),
                    max_sm_mhz=self.read("MaxClockInfo", n.NVML_CLOCK_SM, optional=True),
                    max_mem_mhz=self.read("MaxClockInfo", n.NVML_CLOCK_MEM, optional=True),
                    supported_mask=self.read("SupportedClocksThrottleReasons", optional=True),
                    reason_bits={k:v for k,v in vars(n).items()
                                 if k.startswith("nvmlClocksThrottleReason") and isinstance(v,int)})

    def sample(self):
        n = self.nv
        if self.pids() != self.owner:
            raise RuntimeError("GPU compute process set changed")
        return dict(t=time.monotonic(), sm=self.read("ClockInfo", n.NVML_CLOCK_SM),
                    mem=self.read("ClockInfo", n.NVML_CLOCK_MEM),
                    watts=self.read("PowerUsage")/1000,
                    temp=self.read("Temperature", n.NVML_TEMPERATURE_GPU),
                    gpu=self.read("UtilizationRates").gpu,
                    mask=self.read("CurrentClocksThrottleReasons", optional=True))

    def loop(self):
        try:
            with self.path.open("x") as f:
                while not self.done.is_set():
                    t = time.monotonic()
                    print(json.dumps(self.sample()), file=f, flush=True)
                    self.done.wait(max(0, .1 - (time.monotonic()-t)))
        except Exception as e:
            self.error = e

    def check(self):
        if self.error:
            raise self.error
