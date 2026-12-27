"""训练、统计、作图和结构复核。各步骤失败时保留现场并返回非零退出码。"""
import argparse
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=Path.home()/"Desktop/BJH/cifar-10-batches-py")
    p.add_argument("--profile",choices=["cpu","full"],default="cpu")
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--threads",type=int,default=7)
    p.add_argument("--recheck",action="store_true",help="重新加载每个最佳检查点进行测试集推理")
    a=p.parse_args()
    flags=["--profile",a.profile]
    data=["--data",str(a.data.resolve())]
    for command in [
        ["train.py",*flags,*data,"--device",a.device,"--threads",str(a.threads)],
        ["plots.py",*flags],
        ["verify.py",*flags,*data,*(["--all"] if a.recheck else [])],
    ]:
        print("Running",command,flush=True)
        subprocess.run([sys.executable,"-u",*command],cwd=HERE,check=True)
    print("Output:", HERE/"runs"/a.profile)


if __name__=="__main__":
    main()
