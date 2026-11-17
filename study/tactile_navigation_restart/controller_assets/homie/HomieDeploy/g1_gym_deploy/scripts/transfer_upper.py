import lcm
from lcm_types.arm_action_lcmt import arm_action_lcmt
from lcm_types.hand_action_lcmt import hand_action_lcmt
from lcm_types.command_lcmt import command_lcmt
import numpy as np
import select
import threading
import os
import time
import socket
import pyrealsense2 as rs
import cv2

class UpperHandler:
    def __init__(self):
        self.host = "0.0.0.0"
        self.port = 8766
        self.arm_target = np.zeros(14)
        self.hand_target = np.zeros(14)
        self.command = np.array([0.0, 0.0, 0.0, 0.74])

        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.bind((self.host, self.port))
        self.sock.listen(1) 
        self.conn, self.addr = self.sock.accept()
        self.current_arm_target = np.zeros(14)
        self.lc = lcm.LCM("udpm://239.255.76.67:7667?ttl=255")

    def receive(self):
        data = self.conn.recv(32 * 4)
        if data:
            msg = np.frombuffer(data, dtype=np.float32)
            print(msg[4:18])
            self.command = msg[:4]
            self.arm_target = msg[4:18]
            self.hand_target = msg[18:32]

    def arm_publish(self):
        while True:
            arm_action_error = (self.arm_target - self.current_arm_target) / 50.0
            for item in range(50):
                try:
                    a_time = time.time()
                    self.current_arm_target += arm_action_error
                    arm_action_command = arm_action_lcmt()
                    arm_action_command.act = self.current_arm_target
                    self.lc.publish("arm_action", arm_action_command.encode())
                    time.sleep(max(0.005 - (time.time()-a_time), 0))
                except:
                    pass

    def command_publish(self):
        while True:
            s_time = time.time()
            command = command_lcmt()
            command.command = self.command
            self.lc.publish("pedal_command", command.encode())
            time.sleep(max(0.01 - (time.time()-s_time), 0))

    def hand_publish(self):
        while True:
            try:
                s_time = time.time()
                hand_action_command = hand_action_lcmt()
                hand_action_command.act = self.hand_target
                self.lc.publish("hand_action", hand_action_command.encode())
                time.sleep(max(0.02 - (time.time()-s_time), 0))
            except:
                pass

if __name__ == "__main__":
    handler = UpperHandler()
    # handler.spin()
    arm_thread = threading.Thread(target=handler.arm_publish)
    arm_thread.start()

    hand_thread = threading.Thread(target=handler.hand_publish)
    hand_thread.start()

    command_thread = threading.Thread(target=handler.command_publish)
    command_thread.start()


    while True:
        start_time = time.time()
        handler.receive()