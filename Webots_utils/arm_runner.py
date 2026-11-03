"""
Shared code for ned_controller and scara_controller (Task 1.A).

Each controller gives its motor names, joint limits and fixed joints, then calls
run_arm_controller(). For each set of joint values it:
  1. sends the 3 joint values to the motors (other joints stay fixed),
  2. waits until the joints reach their targets and stop moving,
  3. reads the joint sensors and the TCP position from the supervisor,
     relative to the robot.

     AI- assisted and has been reviewed

"""

import argparse
import csv
import os

from controller import Supervisor

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

POSITION_TOLERANCE = 1e-4  
MOTION_TOLERANCE = 1e-6    
STABLE_STEPS = 10         
TIMEOUT_S = 10.0          

SPEED_FRACTION = 0.2     


def clamp(value, low, high):
    return max(low, min(high, value))


class ArmController:

    def __init__(self, robot, active_names, limits, fixed_motors):
        self.robot = robot
        self.timestep = int(robot.getBasicTimeStep())
        self.limits = limits

        self.motors = [robot.getDevice(name) for name in active_names]
        for name, motor in zip(active_names, self.motors):
            if motor is None:
                raise RuntimeError(f"Motor '{name}' not found - check the name in the scene tree")
            motor.setVelocity(SPEED_FRACTION * motor.getMaxVelocity())

        self.sensors = []
        for motor in self.motors:
            sensor = motor.getPositionSensor()
            if sensor is not None:
                sensor.enable(self.timestep)
            self.sensors.append(sensor)

        for name, value in fixed_motors.items():
            robot.getDevice(name).setPosition(value)

    def read_joints(self):
        return [s.getValue() if s is not None else None for s in self.sensors]

    def move_to(self, targets):

       
        targets = [clamp(q, lo, hi) for q, (lo, hi) in zip(targets, self.limits)]
        for motor, q in zip(self.motors, targets):
            motor.setPosition(q)

        start = self.robot.getTime()
        previous = self.read_joints()
        still_steps = 0

        while self.robot.step(self.timestep) != -1:
            current = self.read_joints()
            elapsed = self.robot.getTime() - start

            if None in current:
                if elapsed > 3.0 / SPEED_FRACTION:
                    return targets, True, elapsed
                continue

            at_target = all(abs(t - c) < POSITION_TOLERANCE for t, c in zip(targets, current))
            not_moving = all(abs(c - p) < MOTION_TOLERANCE for c, p in zip(current, previous))
            still_steps = still_steps + 1 if (at_target and not_moving) else 0
            previous = current

            if still_steps >= STABLE_STEPS:
                return targets, True, elapsed
            if elapsed > TIMEOUT_S:
                return targets, False, elapsed  
        return targets, False, self.robot.getTime() - start  


class TcpReader:

    def __init__(self, robot, tcp_def="TCP"):
        if not robot.getSupervisor():
            raise RuntimeError("Set `supervisor TRUE` on the arm in the world file: the TCP is read "
                               "through the Supervisor API.")
        self.arm_node = robot.getSelf()
       
        self.tcp_node = robot.getFromDef(tcp_def)
        if self.tcp_node is None:
            raise RuntimeError(f"No node with DEF {tcp_def}: put `DEF {tcp_def} Pose {{}}` in the arm's "
                               "tcpSlot (Ned) / handSlot (SCARA) in the world file.")

    def read(self):
      
        pose = self.tcp_node.getPose(self.arm_node)
        return pose[3], pose[7], pose[11]


def project_path(path):
    return path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)


def read_joint_csv(path, motor_names):
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        missing = [name for name in motor_names if name not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path}: missing column(s) {missing}. Expected a header containing "
                             f"{','.join(motor_names)}")
        return [[float(row[name]) for name in motor_names] for row in reader]


def write_results_csv(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)



def visit_configurations(arm, tcp, motor_names, configs, print_each):
    rows = []
    report_every = max(1, len(configs) // 10)
    for i, requested in enumerate(configs):
        commanded, settled, settle_time = arm.move_to(requested)
        measured = arm.read_joints()
        x, y, z = tcp.read()

        row = {"sample": i}
        row.update({f"cmd_{name}": q for name, q in zip(motor_names, commanded)})
        row.update({f"meas_{name}": q for name, q in zip(motor_names, measured)})
        row.update({"settled": int(settled), "settle_time_s": round(settle_time, 3),
                    "tcp_x": x, "tcp_y": y, "tcp_z": z})
        rows.append(row)

        if print_each:
            print(f"cmd={[round(q, 4) for q in commanded]}  meas={[round(q, 4) for q in measured]}  "
                  f"settled={settled}  TCP=({x:.4f}, {y:.4f}, {z:.4f}) m")
        elif (i + 1) % report_every == 0 or not settled:
            note = "" if settled else "  <- did NOT settle at the target"
            print(f"  {i + 1}/{len(configs)} done{note}")
    return rows


def parse_args(robot_name):
    parser = argparse.ArgumentParser(prog=f"{robot_name}_controller")
    parser.add_argument("--input", default=f"data/fk_check/{robot_name}_joints.csv")
    parser.add_argument("--output", default=f"data/fk_check/{robot_name}_webots.csv")
    parser.add_argument("--joints", nargs=3, type=float, metavar="Q")
    parser.add_argument("--quit", action="store_true")
    return parser.parse_args()  


def run_arm_controller(robot_name, motor_names, limits, fixed_motors, demo_configs):
    args = parse_args(robot_name)
    robot = Supervisor()
    arm = ArmController(robot, motor_names, limits, fixed_motors)
    tcp = TcpReader(robot)

    input_path, output_path = project_path(args.input), project_path(args.output)
    if args.joints is not None:
        visit_configurations(arm, tcp, motor_names, [args.joints], print_each=True)
    elif os.path.exists(input_path):
        configs = read_joint_csv(input_path, motor_names)
        print(f"Visiting {len(configs)} configurations from {args.input}")
        rows = visit_configurations(arm, tcp, motor_names, configs, print_each=False)
        write_results_csv(output_path, rows)
        unsettled = sum(1 for row in rows if not row["settled"])
        print(f"Saved {len(rows)} measurements to {args.output} ({unsettled} did not settle)")
    else:
        print(f"{args.input} not found (create it with scripts/make_fk_check_joints.py). "
              f"Running the built-in demo configurations instead:")
        visit_configurations(arm, tcp, motor_names, demo_configs, print_each=True)

    if not args.quit:
        print("Done - pausing the simulation.")
    robot.step(arm.timestep) 
    if args.quit:
        robot.simulationQuit(0)
    else:
        robot.simulationSetMode(Supervisor.SIMULATION_MODE_PAUSE)
    while robot.step(arm.timestep) != -1:
        pass
