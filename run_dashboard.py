import sys
import os
import subprocess
import time

def kill_port_80():
    """
    强制清理占用 80 端口的僵尸进程 (针对 Ubuntu 环境)
    """
    print("🔍 [Launcher] Checking Port 80 status...")
    try:
        # 使用 lsof 查找占用 80 端口的进程 PID
        # -t: 仅输出 PID, -i:80: 端口 80
        pid_bytes = subprocess.check_output(["lsof", "-t", "-i:80"])
        pids = pid_bytes.decode().strip().split('\n')
        
        for pid in pids:
            if pid:
                print(f"⚠️ Port 80 is busy (PID {pid}). Killing it...")
                subprocess.run(["kill", "-9", pid])
        
        time.sleep(2) # 等待释放
        print("✅ Port 80 cleared.")
        
    except subprocess.CalledProcessError:
        # lsof 返回非 0 状态码表示没有找到进程，这是好事
        print("✅ Port 80 is free.")
    except Exception as e:
        print(f"⚠️ Port check warning (ignorable): {e}")

def main():
    # 1. 确定路径
    base_dir = os.path.dirname(os.path.abspath(__file__))
    target_path = os.path.join(base_dir, "sidecar_antithesis", "human_interface", "dashboard_entry.py")
    
    if not os.path.exists(target_path):
        print(f"❌ Error: Cannot find dashboard entry at {target_path}")
        return

    # 2. 清理旧进程
    kill_port_80()

    # 3. 设置环境变量
    # 强制 Streamlit 不弹浏览器，不显示开发提示
    os.environ["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"
    os.environ["STREAMLIT_SERVER_HEADLESS"] = "true"

    # 4. 构造启动命令
    # 使用 sys.executable 确保使用当前 venv 的 python 解释器
    cmd = [
        sys.executable, "-m", "streamlit", "run", target_path,
        "--server.port=80",
        "--server.address=0.0.0.0",
        "--global.developmentMode=false",
        "--theme.base=dark"
    ]

    print(f"🚀 QuantBot Dashboard Launching on Port 80...")
    print(f"🌐 Access URL: http://43.128.227.95")
    
    # 5. 执行 (接管当前进程)
    # 使用 execv 替换当前进程，这样 Systemd 可以直接监控 Streamlit
    os.execv(sys.executable, cmd)

if __name__ == "__main__":
    main()