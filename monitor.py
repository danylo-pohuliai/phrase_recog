import serial
import sys
import os
import math

PORT = 'COM11'
BAUD = 115200

os.system("color")

try:
    ser = serial.Serial(PORT, BAUD, timeout=1)
    print(f"Підключено до {PORT}. Чекаю на аудіодані від нейромережі...\n")
    
    data = {'noise': 0.0, 'target_phrase': 0.0, 'unknown': 0.0}
    timing_info = "--"
    
    print("\n\n\n\n") 
    
    while True:
        line = ser.readline().decode('utf-8', errors='ignore').strip()        
        if ":" in line and any(k in line for k in ['noise', 'target_phrase', 'unknown']):
            parts = line.split(':')
            if len(parts) >= 2:
                label = parts[0].strip()
                val_str = parts[1].replace('%', '').strip()
                
                try:
                    val = float(val_str)
                    if math.isnan(val): 
                        val = 0.0
                except ValueError:
                    val = 0.0
                
                if label in data:
                    data[label] = val
                
        elif line.startswith("timing:"):
            timing_info = line.replace("timing:", "").strip()
            
            sys.stdout.write('\033[4A')
            
            for key in ['noise', 'target_phrase', 'unknown']:
                val = data[key]
                bar_len = int(val / 5) 
                bar = '█' * bar_len + '░' * (20 - bar_len)
                
                if val > 75.0:
                    color = '\033[92m' 
                    reset = '\033[0m'  
                else:
                    color = ''
                    reset = ''
                
                print(f"{color}{key.ljust(13)} | {bar} | {val:5.0f}%{reset} \033[K")
            
            print(f"Час інференсу (DSP + ML): {timing_info} мс \033[K")
            sys.stdout.flush()

except serial.SerialException:
    print(f"\nПомилка: Не вдалося відкрити порт {PORT}. Перевір підключення або закрий Монітор порту в Arduino IDE.")
except KeyboardInterrupt:
    print("\n\nРоботу зупинено.")
finally:
    if 'ser' in locals() and ser.is_open:
        ser.close()