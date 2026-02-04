import os
import sys
import subprocess

def install_systemd_service():
    """
    为 Ubuntu Server 自动生成并注册 Systemd 服务
    """
    service_name = "quantbot_dashboard"
    
    # 获取当前环境信息
    cwd = os.path.dirname(os.path.abspath(__file__))
    python_exec = sys.executable # 获取当前 venv 的 python 路径
    launcher_path = os.path.join(cwd, "run_dashboard.py")
    
    print(f"📍 Project Path: {cwd}")
    print(f"🐍 Python Path:  {python_exec}")
    
    # 定义 Systemd 服务内容
    # Restart=always 保证了如果程序崩了，Ubuntu 会自动重启它
    service_content = f"""[Unit]
Description=QuantBot V3 Dashboard Service
After=network.target

[Service]
Type=simple
User=root
WorkingDirectory={cwd}
ExecStart={python_exec} -u {launcher_path}
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
"""
    
    service_file_path = f"/etc/systemd/system/{service_name}.service"
    
    print(f"\n🛠️ Creating service file at: {service_file_path}")
    try:
        # 1. 写入服务文件
        with open(service_file_path, "w") as f:
            f.write(service_content)
            
        # 2. 重载守护进程
        print("⚙️ Reloading systemd daemon...")
        subprocess.run(["systemctl", "daemon-reload"], check=True)
        
        # 3. 启用并重启服务
        print(f"🚀 Enabling and starting {service_name}...")
        subprocess.run(["systemctl", "enable", service_name], check=True)
        subprocess.run(["systemctl", "restart", service_name], check=True)
        
        print("\n✅ INSTALLATION SUCCESS!")
        print("---------------------------------------------------")
        print("The dashboard is now running as a background service.")
        print(f"🌐 Open Browser: http://43.128.227.95")
        print("---------------------------------------------------")
        print("📋 Useful Commands:")
        print(f"   Check Status:  systemctl status {service_name}")
        print(f"   View Logs:     journalctl -u {service_name} -f")
        print(f"   Stop Service:  systemctl stop {service_name}")
        print(f"   Restart:       systemctl restart {service_name}")
        
    except Exception as e:
        print(f"❌ Installation Failed: {e}")
        print("Note: You must run this script as ROOT (which you seem to be).")

if __name__ == "__main__":
    install_systemd_service()