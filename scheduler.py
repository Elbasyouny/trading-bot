"""Create or remove the Windows Task Scheduler task that runs paper trading every day.

  python scheduler.py install        daily at 08:00 Kuwait time; a missed run starts as soon as possible
  python scheduler.py remove
  python scheduler.py show           print the task definition without installing anything
  python scheduler.py install-live   REAL money, Mon-Fri 17:45 Kuwait; only after live_trade.py --arm
  python scheduler.py remove-live

Why 08:00 Kuwait (05:00 UTC): by then the US session has closed (4:15 pm New York is 00:15 Kuwait
in winter, 23:15 in summer) and so has the daily crypto candle (midnight UTC is 03:00 Kuwait).

The task runs only while you're logged in, so no password is stored. It uses pythonw.exe, so no
window pops up; everything goes to paper/paper_trade.log (status.bat shows the result).
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from datetime import date, timedelta
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parent
TASK_NAME = r"\TradingBot\Paper trading"
RUN_AT = "08:00:00+03:00"      # Kuwait time (UTC+3, no daylight saving): same moment whatever the PC's time zone


def task_xml(pythonw: Path, workdir: Path, first_day: date) -> str:
    return f"""<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <RegistrationInfo>
    <Description>Trading bot: daily paper trading run (fake money). Created by {escape(str(ROOT / 'scheduler.py'))}.</Description>
  </RegistrationInfo>
  <Triggers>
    <CalendarTrigger>
      <StartBoundary>{first_day.isoformat()}T{RUN_AT}</StartBoundary>
      <Enabled>true</Enabled>
      <ScheduleByDay><DaysInterval>1</DaysInterval></ScheduleByDay>
    </CalendarTrigger>
  </Triggers>
  <Principals>
    <Principal id="Author">
      <LogonType>InteractiveToken</LogonType>
      <RunLevel>LeastPrivilege</RunLevel>
    </Principal>
  </Principals>
  <Settings>
    <StartWhenAvailable>true</StartWhenAvailable>
    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>
    <RunOnlyIfNetworkAvailable>false</RunOnlyIfNetworkAvailable>
    <ExecutionTimeLimit>PT2H</ExecutionTimeLimit>
    <RestartOnFailure>
      <Interval>PT30M</Interval>
      <Count>3</Count>
    </RestartOnFailure>
    <Enabled>true</Enabled>
  </Settings>
  <Actions Context="Author">
    <Exec>
      <Command>{escape(str(pythonw))}</Command>
      <Arguments>paper_trade.py</Arguments>
      <WorkingDirectory>{escape(str(workdir))}</WorkingDirectory>
    </Exec>
  </Actions>
</Task>
"""


LIVE_TASK = r"\TradingBot\Live trading"
# 17:45 Kuwait = 9:45 New York in winter, 10:45 in summer: inside market hours. Then every hour until
# 23:45 Kuwait (15:45 New York in winter): one check an hour when live.check_every_hour is on;
# otherwise the later runs just say "already traded today".
LIVE_HOURS = [f"{h}:45:00+03:00" for h in range(17, 24)]


def live_task_xml(pythonw: Path, workdir: Path, first_day: date) -> str:
    """Monday-Friday at 17:45, 18:45, ... 23:45 Kuwait: REAL orders, only if live trading is armed
    (live_trade.py --arm). A missed run is NOT started later: outside market hours it couldn't trade anyway.
    WakeToRun: a sleeping PC wakes up for it (not a PC that is shut down). Windows must allow
    wake timers: Control Panel > Power Options > Change plan settings > Change advanced power
    settings > Sleep > Allow wake timers = Enable."""
    xml = task_xml(pythonw, workdir, first_day)
    # One trigger per hour, not one trigger repeated every hour: Windows sets its wake-up alarm only
    # for a trigger's start, never for its repeats (powercfg /waketimers at 18:45 on 2026-12-03 showed
    # the alarm for the next day's 17:45, not 19:45), so a PC put to sleep slept through the repeats.
    start, end = xml.index("  <Triggers>"), xml.index("</Triggers>") + len("</Triggers>\n")
    triggers = "".join(f"""    <CalendarTrigger>
      <StartBoundary>{first_day.isoformat()}T{at}</StartBoundary>
      <Enabled>true</Enabled>
      <ScheduleByWeek><WeeksInterval>1</WeeksInterval><DaysOfWeek><Monday /><Tuesday /><Wednesday /><Thursday /><Friday /></DaysOfWeek></ScheduleByWeek>
    </CalendarTrigger>
""" for at in LIVE_HOURS)
    xml = xml[:start] + "  <Triggers>\n" + triggers + "  </Triggers>\n" + xml[end:]
    xml = xml.replace("<StartWhenAvailable>true</StartWhenAvailable>", "<StartWhenAvailable>false</StartWhenAvailable>")
    xml = xml.replace("<ExecutionTimeLimit>", "<WakeToRun>true</WakeToRun>\n    <ExecutionTimeLimit>")
    xml = xml.replace("<Arguments>paper_trade.py</Arguments>", "<Arguments>live_trade.py --live --scheduled</Arguments>")
    return xml.replace("daily paper trading run (fake money)", "LIVE trading run with REAL money (Mon-Fri)")


def install_live() -> int:
    import live_trade
    import yaml
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    if not live_trade.is_armed(cfg):
        print("Live trading is not armed. First run:  .venv\\Scripts\\python live_trade.py --arm")
        return 2
    # First day today: installed before 23:45 on a weekday, today's remaining hourly runs happen too.
    # (Safe because a missed live run is never started late: StartWhenAvailable is off.)
    xml = live_task_xml(_pythonw(), ROOT, date.today())
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "task.xml"
        path.write_text(xml, encoding="utf-16")
        res = subprocess.run(["schtasks", "/Create", "/TN", LIVE_TASK, "/XML", str(path), "/F"],
                             capture_output=True, text=True)
    print((res.stdout + res.stderr).strip())
    if res.returncode == 0:
        print("REAL-money trading will run Monday to Friday from 17:45 Kuwait time, every hour until 23:45, "
              "waking the PC from sleep (not from shut down). Stop it with unschedule_live.bat.")
    return res.returncode


def remove_live() -> int:
    if subprocess.run(["schtasks", "/Query", "/TN", LIVE_TASK], capture_output=True).returncode != 0:
        print("No live trading task is scheduled.")
        return 0
    res = subprocess.run(["schtasks", "/Delete", "/TN", LIVE_TASK, "/F"], capture_output=True, text=True)
    print((res.stdout + res.stderr).strip())
    return res.returncode


def _pythonw() -> Path:
    exe = ROOT / ".venv" / "Scripts" / "pythonw.exe"
    if not exe.exists():
        sys.exit(f"{exe} not found. Run setup.bat first.")
    return exe


def install() -> int:
    # First start tomorrow, so installing after 08:00 doesn't count as a "missed" run today.
    xml = task_xml(_pythonw(), ROOT, date.today() + timedelta(days=1))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "task.xml"
        path.write_text(xml, encoding="utf-16")          # schtasks wants UTF-16
        res = subprocess.run(["schtasks", "/Create", "/TN", TASK_NAME, "/XML", str(path), "/F"],
                             capture_output=True, text=True)
    print((res.stdout + res.stderr).strip())
    if res.returncode != 0:
        print("Could not create the task.")
        return res.returncode
    show_installed()
    print("\nPaper trading will run every day at 08:00 Kuwait time, and as soon as possible after a "
          "missed start (PC off or asleep). Check results with status.bat.")
    return 0


def remove() -> int:
    if subprocess.run(["schtasks", "/Query", "/TN", TASK_NAME], capture_output=True).returncode != 0:
        print("No daily paper trading task is scheduled, so there is nothing to remove.")
        return 0
    res = subprocess.run(["schtasks", "/Delete", "/TN", TASK_NAME, "/F"], capture_output=True, text=True)
    print((res.stdout + res.stderr).strip())
    return res.returncode


def show_installed() -> None:
    res = subprocess.run(["schtasks", "/Query", "/TN", TASK_NAME, "/V", "/FO", "LIST"], capture_output=True, text=True)
    keep = ("TaskName", "Next Run Time", "Status", "Last Run Time", "Last Result", "Task To Run", "Start In")
    for line in res.stdout.splitlines():
        if line.strip().startswith(keep):
            print(line)
    if res.returncode != 0:
        print((res.stdout + res.stderr).strip())


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "install":
        sys.exit(install())
    if cmd == "remove":
        sys.exit(remove())
    if cmd == "install-live":
        sys.exit(install_live())
    if cmd == "remove-live":
        sys.exit(remove_live())
    if cmd == "show":
        print(task_xml(ROOT / ".venv" / "Scripts" / "pythonw.exe", ROOT, date.today()))
        sys.exit(0)
    sys.exit(__doc__)
