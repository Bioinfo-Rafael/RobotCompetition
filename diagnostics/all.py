import argparse
from .analyze import analyze_run
from .build_report import build_report
def main():
 p=argparse.ArgumentParser();p.add_argument("run");a=p.parse_args();analyze_run(a.run);print(build_report(a.run))
if __name__=="__main__":main()
