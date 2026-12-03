# Design brief: housing for the Ground Control dancing robot

This brief is for designing a 3D-printable structure that turns an existing basic chassis into one dancing robot. It describes **what the structure has to do**, not what it should look like. The look is a later polishing pass; the brief only lists the visual elements that have to work (the LED matrix face and the camera's view).

Anything marked **[confirm]** is unknown and must be measured or asked about before you commit geometry to it. Don't invent component dimensions.

---

## 1. The project in one paragraph

Ground Control is a university robotics project (Tufts ME193). A small language model runs **on the robot itself**, on an Arduino UNO Q. It takes spoken, typed or MQTT commands ("dance a waltz", "wave your arms while you shimmy", "copy my moves") and turns them into plans. The robot then dances: it drives on wheels, twists at the waist and moves two arms, all in time to a beat. The UNO Q's built-in LED matrix shows a stick figure dancing the same moves. A webcam will let the robot watch a person and copy or learn their moves. The housing has to hold all of this together, let every motion happen freely, and keep the electronics cool, reachable and connected.

## 2. The robot's body: three motion groups

The software treats the robot as **one body with three parts**. The structure has to give each part its full range of motion without collisions.

| Part | Actuator | What it does | Range and speed the software uses |
|---|---|---|---|
| **Legs** | 2 DC gear motors with wheels, driven by a motor driver from the UNO Q (left motor on pins D5/D6, right on D9/D10) | Pulses forward and back, rocks in place (wheels opposite), pivots, and spins continuously | PWM up to 255 (full speed), direction changes as fast as every 16th note (about 94 ms at 160 bpm) |
| **Waist** | 1 LEGO Single Motor (LEGO Education, Bluetooth) | Rotates the whole upper body (torso, arms and anything mounted on it) left and right about a vertical axis | ±45° from facing forward, at speeds up to full |
| **Arms** | 1 LEGO Double Motor (LEGO Education, Bluetooth): output A = left arm, output B = right arm | Each arm swings in a vertical plane beside the torso | −30° to +130° (0° = hanging straight down, 90° = straight out to the side, about 125° = up), up to about 8 position changes per second |

What this means for the structure:

1. **The waist is a real rotary joint.** Everything above it turns ±45°. The torso's weight and the arms' moving load must rest on a bearing or turntable, not on the LEGO motor's output alone. The motor only supplies the rotation.
2. **The arms need a clear swept volume.** At any waist angle from −45° to +45°, each arm must swing through −30° to +130° without hitting the torso, the head area, the other arm, the camera, the wheels or the base.
3. **Dancing is violent for a small robot.** Spins, rapid back-and-forth wheel pulses and sharp arm hits all transmit shocks. It must not tip over during a full-speed spin or a hard stop, so keep the centre of gravity low and between the wheels. Nothing may rattle loose; every component needs positive retention, not friction alone.
4. **It runs on a tabletop.** Moves are short (a few seconds) and it mostly dances in place, so traction and stability matter more than top speed.

## 3. What has to fit, and what each item needs

| Component | Functional needs |
|---|---|
| **Arduino UNO Q** (the brain) | The **LED matrix on the board is the robot's face**: it must be visible from the front, ideally from about 1–3 m away. **USB-C must stay reachable** (it is used for programming over adb and for power). It runs hot: around 55–65 °C under load while the language model is working, so leave **airflow around the board** and don't seal it in a closed box. Its Wi-Fi and Bluetooth must reach the LEGO motors and the network, so **no metal enclosure** around it. Mount it with its own mounting holes. [confirm board dimensions and hole pattern] |
| **Motor driver** for the two wheel motors | Short wires to the wheel motors and to the UNO Q pins. It may get warm, so give it airflow. [confirm model and size] |
| **2 wheel motors + wheels** | Rigid mounting (the existing chassis appears to have side mounts for them; see section 5). The wheels need clearance from the body at full travel, and the drive must not bind. Whatever else touches the table (casters, skids) has to let the robot spin in place. [confirm motor and wheel models and sizes] |
| **Battery** | Powers the wheel motors through the driver and probably the UNO Q. It's the heaviest item, so **mount it as low as possible**, near the centre between the wheels. It must be **removable or chargeable without taking the robot apart**, with retention that survives spins. A power switch should be reachable. [confirm battery type, voltage, size, and whether it also powers the board] |
| **LEGO Single Motor** (waist) | Sits on the base (the non-rotating part) and drives the upper body's rotation. Its **power button must stay reachable** (LEGO motors are switched on by hand). LEGO motors have **Technic interfaces** (pin holes on an 8 mm grid, cross-axle outputs), so use Technic-compatible pin and axle features to mount and couple them, rather than glue or press fits. [confirm the exact LEGO motor model, dimensions and whether the output is a cross axle] |
| **LEGO Double Motor** (arms) | Rides on the upper body (it rotates with the waist). Its two outputs drive the left and right arms. Power button reachable. Technic interfaces as above. [confirm model and dimensions] |
| **USB hub** | Connects the webcam (and later possibly a microphone) to the UNO Q's USB-C. It needs secure mounting, strain relief on cables, and a cable route that doesn't cross the waist joint. [confirm hub model and size] |
| **Webcam** | Used for pose tracking: the robot watches a person 1.5–3 m in front of it and copies their arm movements. It needs a **clear, forward-facing view** at a height that can see a standing person's upper body, and it must stay **outside the arms' swept volume** so the arms never block the view. A **stable mount** is needed: vibration blurs the image. [confirm webcam model and size] |

### Where the camera goes: a decision to make with Luca

- **Camera on the base (does not turn with the waist): recommended.** The view stays steady and pointed at the person, and the camera's USB cable doesn't have to cross the rotating joint.
- **Camera on the torso (turns with the waist).** It looks more "alive", but the image swings ±45° with every twist, and its cable must cross the joint.

## 4. Cables and the waist joint

1. **The LEGO motors are wireless (Bluetooth).** If they run on their own internal batteries, the upper body carries no cables at all, and nothing has to cross the waist. [confirm the LEGO motors are self-powered] That's the main reason to keep the camera, hub, UNO Q, driver and battery on the base.
2. **If anything must cross the waist,** route it through or beside the rotation axis with enough slack for ±45° plus margin, and protect it from pinching at the extremes.
3. **Strain relief on every connector** that sees vibration, especially USB-C on the UNO Q and the wheel motor leads.

## 5. The existing chassis (attached image)

The screenshot shows a basic printed chassis. Here is my reading of it; please **[confirm]** each point:

1. A flat base plate with several cutouts and a pattern of small mounting holes, probably for the electronics.
2. Two downward tabs with holes, one with a hex pocket for a nut. These are likely the wheel motor or axle mounts.
3. Upright rectangular frames at the front and back. One is a large rounded loop at the rear, which could be a handle, a bumper or an upper-body support.
4. Side rails along the edges, with holes.

Treat the chassis as the starting point. Reuse its mounting features where they fit the functional needs above, and say clearly where you change it.

## 6. Requirements checklist

1. Holds every component in section 3, each with positive retention that survives spins, rapid wheel reversals and arm hits.
2. Waist: a supported rotary joint, ±45°, driven by the LEGO Single Motor. The motor is not the bearing.
3. Arms: a clear swept volume from −30° to +130° for both arms, at every waist angle.
4. Stable: no tipping in a full-speed spin or a hard stop, with a low centre of gravity and the battery low and centred.
5. The LED matrix (the face) is visible from the front.
6. The webcam has an unobstructed forward view at person height, and its mount damps vibration.
7. The UNO Q has airflow and no metal shielding, and the motor driver has airflow.
8. Reachable without taking anything apart: the UNO Q's USB-C, the battery (swap or charge), the power switch, and the power buttons on both LEGO motors.
9. Cables are routed and strain-relieved; nothing crosses the waist unless unavoidable, and then only with slack.
10. Printable on a typical FDM printer (PLA or PETG), as separate parts that fit the print bed, with as few supports as is practical. [confirm the printer and bed size] Use standard fasteners (M3 or whatever the chassis uses [confirm]) and Technic pins or axles for the LEGO parts.
11. Easy to service: components can be swapped without reprinting.

## 7. What to deliver

1. Parametric CAD (the screenshot looks like Onshape), with **key dimensions as variables** (component sizes, clearances, waist angle), because many sizes are still [confirm].
2. A part list: each printed part with its purpose and print orientation, plus the fasteners and Technic parts needed.
3. An assembly order.
4. A short check showing each requirement in section 6 is met (for example the arm sweep at waist ±45°, and where the centre of gravity sits).
5. A list of every assumption you made in place of a [confirm] item.

## 8. Not in scope

Styling, colors, decorative shells and the final look come in a later polishing pass. Leave mounting points or surfaces for a decorative outer shell, but don't design one.
