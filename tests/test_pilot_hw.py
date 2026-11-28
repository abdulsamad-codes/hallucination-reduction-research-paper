"""Tests for the corrected hardware comparison used by gate G3 (no model, no network)."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from codes import pilot_report

SMI = 'Thu Nov 26 14:36:59 2026       \n+-----------------------------------------------------------------------------------------+\n| NVIDIA-SMI 580.178.04             Driver Version: 580.178.04     CUDA Version: 13.0     |\n+-----------------------------------------+------------------------+----------------------+\n| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |\n| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |\n|                                         |                        |               MIG M. |\n|=========================================+========================+======================|\n|   0  Tesla T4                       Off |   00000000:00:04.0 Off |                    0 |\n| N/A   75C    P0             33W /   70W |    2367MiB /  15360MiB |      0%      Default |\n|                                         |                        |                  N/A |\n+-----------------------------------------+------------------------+----------------------+\n|   1  Tesla T4                       Off |   00000000:00:05.0 Off |                    0 |\n| N/A   39C    P8             14W /   70W |       0MiB /  15360MiB |      0%      Default |\n|                                         |                        |                  N/A |\n+-----------------------------------------+------------------------+----------------------+\n\n+-----------------------------------------------------------------------------------------+\n| Processes:                                                                              |\n|  GPU   GI   CI              PID   Type   Process name                        GPU Memory |\n|        ID   ID                                                               Usage      |\n|=========================================================================================|\n|    0   N/A  N/A              50      C   /usr/bin/python3                       2364MiB |\n+-----------------------------------------------------------------------------------------+\n'
LSCPU = 'Architecture:                            x86_64\nCPU op-mode(s):                          32-bit, 64-bit\nAddress sizes:                           46 bits physical, 48 bits virtual\nByte Order:                              Little Endian\nCPU(s):                                  4\nOn-line CPU(s) list:                     0-3\nVendor ID:                               GenuineIntel\nModel name:                              Intel(R) Xeon(R) CPU @ 2.00GHz\nCPU family:                              6\nModel:                                   85\nThread(s) per core:                      2\nCore(s) per socket:                      2'


def meta(smi=SMI, lscpu=LSCPU, smi_code=0, lscpu_code=0):
    return {"hardware": {"nvidia_smi": {"returncode": smi_code, "stdout": smi},
                         "lscpu_head": {"returncode": lscpu_code, "stdout": lscpu}}}


class HardwareComparisonTests(unittest.TestCase):
    def test_signature_fields(self):
        self.assertEqual(pilot_report.hardware_signature(meta()), {
            "gpu_names": ["Tesla T4", "Tesla T4"], "driver_version": "580.178.04", "cuda_version": "13.0",
            "cpu_model": "Intel(R) Xeon(R) CPU @ 2.00GHz", "cpu_count": 4})

    def test_volatile_text_is_ignored(self):
        later = (SMI.replace("Thu Nov 26 14:36:59 2026", "Thu Nov 26 15:02:11 2026").replace("75C", "61C")
                 .replace("2367MiB", "9121MiB").replace("2364MiB", "9118MiB").replace("33W", "58W"))
        self.assertNotEqual(later, SMI)
        self.assertTrue(pilot_report.same_hardware([meta(), meta(later), meta(SMI)]))

    def test_different_gpu_or_driver_or_cuda_is_detected(self):
        self.assertFalse(pilot_report.same_hardware([meta(), meta(SMI.replace("Tesla T4", "Tesla P100-PCIE-16GB"))]))
        self.assertFalse(pilot_report.same_hardware([meta(), meta(SMI.replace("580.178.04", "575.57.08"))]))
        self.assertFalse(pilot_report.same_hardware([meta(), meta(SMI.replace("CUDA Version: 13.0", "CUDA Version: 12.4"))]))

    def test_different_cpu_is_detected(self):
        self.assertFalse(pilot_report.same_hardware([meta(), meta(lscpu=LSCPU.replace("2.00GHz", "2.20GHz"))]))
        self.assertFalse(pilot_report.same_hardware([meta(), meta(lscpu=LSCPU.replace("CPU(s):                                  4", "CPU(s):                                  8"))]))

    def test_missing_or_failed_hardware_text_is_false(self):
        self.assertFalse(pilot_report.same_hardware([]))
        self.assertFalse(pilot_report.same_hardware([{}]))
        self.assertFalse(pilot_report.same_hardware([meta(), meta(smi_code=1)]))
        self.assertFalse(pilot_report.same_hardware([meta(smi="", lscpu=LSCPU)]))


if __name__ == "__main__":
    unittest.main()
