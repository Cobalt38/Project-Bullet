"""
chomp.py — struttura essenziale di CHOMP, con pybullet per FK/Jacobiana.

Pensato per essere importato da un processo che ha GIA' una connessione
pybullet attiva e un robot GIA' caricato (es. run_mp.py / ArmProcess):
chomp.py non chiama mai p.connect() ne' p.loadURDF() da solo. Prima di
usare qualsiasi altra funzione, chiama init_chomp(robot_id, cfg).
"""
import time
import numpy as np
import pybullet as p

N = 40
EPS = 0.1
W_OBS = 10.0
STEP = 0.05
ROBOT_RADIUS = 0.05     # raggio approssimato del braccio (sfera per link)

# --- ostacoli come sfere: lista di (centro np.array(3,), raggio) -------
# Personalizza in base al workspace di ciascun braccio (vedi cfg["mapoffset"]).
OBSTACLES = [
    (np.array([0.3, -0.3, 0.5]), 0.10),
]

GHOST_ID = None
GHOST_ALPHA = 1.0

# --- stato impostato da init_chomp() ------------------------------------
ROBOT_ID = None
ARM_JOINTS = None
EE_LINK_INDEX = None
MOVABLE_JOINTS = None
ARM_DOF_IDX = None
DOF = None


def init_chomp(robot_id, cfg):
    """
    Collega chomp.py a un robot GIA' caricato, in una connessione pybullet
    GIA' attiva. Va chiamata una volta per ogni ArmProcess, dopo
    self._load_robot(), passando self._robot e self.cfg.
    """
    global ROBOT_ID, ARM_JOINTS, EE_LINK_INDEX, MOVABLE_JOINTS, ARM_DOF_IDX, DOF

    ROBOT_ID = robot_id
    ARM_JOINTS = cfg["arm_joints"]
    EE_LINK_INDEX = cfg["ee_link_index"]
    DOF = len(ARM_JOINTS)

    # pybullet vuole positions/velocities/accelerations lunghe quanto i DoF
    # mobili (esclude i giunti FIXED), non quanto p.getNumJoints().
    MOVABLE_JOINTS = [j for j in range(p.getNumJoints(ROBOT_ID))
                      if p.getJointInfo(ROBOT_ID, j)[2] != p.JOINT_FIXED]
    ARM_DOF_IDX = [MOVABLE_JOINTS.index(j) for j in ARM_JOINTS]


def get_current_q():
    """Legge la posa attuale dei 7 giunti direttamente dal robot in pybullet."""
    return np.array([p.getJointState(ROBOT_ID, j)[0] for j in ARM_JOINTS])


def finite_diff_matrix(n):
    K = np.zeros((n + 1, n))
    for i in range(n):
        K[i, i] = -1
        if i > 0:
            K[i, i - 1] = 1
    K[n, n - 1] = 1
    return K


def forward_kinematics(q, robot_id=None):
    """
    Imposta i 7 giunti a q, poi per ogni link del braccio (+ TCP) ritorna
    (posizione 3D del link, Jacobiana 3xDOF di quel punto).
    """
    rid = robot_id if robot_id is not None else ROBOT_ID
    for j, val in zip(ARM_JOINTS, q):
        p.resetJointState(rid, j, val)

    points, jacobians = [], []
    control_links = ARM_JOINTS + [EE_LINK_INDEX]
    for link_idx in control_links:
        state = p.getLinkState(rid, link_idx, computeForwardKinematics=True)
        pos = np.array(state[4])  # world position del frame URDF del link

        all_q = [p.getJointState(rid, j)[0] for j in MOVABLE_JOINTS]
        jac_t, _ = p.calculateJacobian(
            rid, link_idx, localPosition=[0, 0, 0],
            objPositions=all_q,
            objVelocities=[0.0] * len(MOVABLE_JOINTS),
            objAccelerations=[0.0] * len(MOVABLE_JOINTS),
        )
        jac_t = np.array(jac_t)[:, ARM_DOF_IDX]  # sempre le stesse 7 colonne
        points.append(pos)
        jacobians.append(jac_t)
    return points, jacobians


def sphere_distance(pos):
    """Distanza minima (con segno) fra `pos` e l'ostacolo sferico piu' vicino,
    gia' scontato il raggio del robot. Ritorna anche la direzione (unit vector)
    che punta lontano dall'ostacolo."""
    best_d, best_dir = np.inf, np.zeros(3)
    for center, radius in OBSTACLES:
        diff = pos - center
        dist_centers = np.linalg.norm(diff) + 1e-9
        d = dist_centers - radius - ROBOT_RADIUS
        if d < best_d:
            best_d, best_dir = d, diff / dist_centers
    return best_d, best_dir


def obstacle_grad(q, robot_id=None):
    """Gradiente del costo di ostacolo in joint space per la config q.
    Ritorna anche la posizione 3D del TCP, cosi' chi chiama puo' riusarla
    (es. per la visualizzazione) senza richiamare forward_kinematics."""
    points, jacobians = forward_kinematics(q, robot_id=robot_id)
    grad = np.zeros(DOF)
    for pos, J in zip(points, jacobians):
        d, direction = sphere_distance(pos)
        if d < EPS:
            dc_dd = -1.0 if d < 0 else (d - EPS) / EPS
            grad += J.T @ (dc_dd * direction)
    tcp_pos = points[-1]  # ultimo punto = TCP (vedi control_links)
    return grad, tcp_pos


def chomp_plan(q_start, q_goal, iters=200, robot_id=None):
    K = finite_diff_matrix(N)
    A = K.T @ K
    Ainv = np.linalg.inv(A)

    b = np.zeros((N, DOF))
    b[0] = -q_start
    b[-1] = -q_goal

    alphas = np.linspace(0, 1, N + 2)[1:-1]
    xi = np.outer(alphas, q_goal - q_start) + q_start   # init: linea retta

    ee_positions = None
    for it in range(iters):
        grad_smooth = A @ xi + b

        results = [obstacle_grad(q, robot_id=robot_id) for q in xi]
        grad_obs = np.array([g for g, _ in results])
        xi -= STEP * (Ainv @ (grad_smooth + W_OBS * grad_obs))

        if it == iters - 1:  # ultima iterazione: salva i punti TCP, gia' pronti
            ee_positions = [pos for _, pos in results]

    return xi, ee_positions


# --------------------------------------------------------------------------
# Visualizzazione / applicazione al robot
# --------------------------------------------------------------------------

def show_obstacles():
    """Disegna le sfere degli ostacoli in pybullet (solo visuale, no collisione fisica)."""
    for center, radius in OBSTACLES:
        shape = p.createVisualShape(p.GEOM_SPHERE, radius=radius, rgbaColor=[0, 1, 0, 0.5])
        p.createMultiBody(baseVisualShapeIndex=shape, basePosition=center.tolist())


def visualize_trajectory(ee_positions):
    """Disegna la linea rossa fra i punti TCP gia' calcolati durante CHOMP."""
    for i in range(len(ee_positions) - 1):
        p.addUserDebugLine(ee_positions[i], ee_positions[i + 1], [1, 0, 0], 2, lifeTime=0)


def apply_trajectory(trajectory, delay=0.1):
    """Applica la traiettoria calcolata al robot in pybullet, un waypoint alla volta."""
    for q in trajectory:
        for j, val in zip(ARM_JOINTS, q):
            p.resetJointState(ROBOT_ID, j, val)
        p.stepSimulation()
        if delay:
            time.sleep(delay)

def show_ghost(q_goal, urdf_path, robopos):
    global GHOST_ID
    if GHOST_ID is None:
        p.setPhysicsEngineParameter(enableFileCaching=0)
        GHOST_ID = p.loadURDF(urdf_path, basePosition=robopos, useFixedBase=True)
        for link in range(-1, p.getNumJoints(GHOST_ID)):
            p.setCollisionFilterGroupMask(GHOST_ID, link, collisionFilterGroup=0, collisionFilterMask=0)
    for link in range(-1, p.getNumJoints(GHOST_ID)):
        p.changeVisualShape(GHOST_ID, link, rgbaColor=[0.6, 0.6, 0.6, GHOST_ALPHA])
    for j, val in zip(ARM_JOINTS, q_goal):
        p.resetJointState(GHOST_ID, j, val)

def hide_ghost():
    if GHOST_ID is None:
        return
    for link in range(-1, p.getNumJoints(GHOST_ID)):
        p.changeVisualShape(GHOST_ID, link, rgbaColor=[0.6, 0.6, 0.6, 0.0])

def set_ghost_pose(q):
    for j, val in zip(ARM_JOINTS, q):
        p.resetJointState(GHOST_ID, j, val)