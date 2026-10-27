import numpy as np
import pybullet as p
import pybullet_data

# ---------------------------------------------------------------------------
# Configurazione bracci
# ---------------------------------------------------------------------------

CONFIGS = {
    "right": {
        "side":          "right",
        "rest_pose":     [0, 0, 0, 1.2, 0, 0, 0],
        "arm_joints":    [2, 3, 4, 5, 6, 7, 8],
        "ee_link_index": 10,
        "urdf_path":     "biarm_model/openarm_right.urdf",
        "robopos":       [0, 0, 0],
        "mapsize":       [2.0, 2.0, 2.0],
        "mapoffset":     [0, -0.9, 1],
        "target_color":  [1, 0, 0, 1],           # rosso
        "cylinder_color":[0, 0.5, 1, 0.35],      # blu
        "target_start":  [1, -0.75, 0.1],
    },
    "left": {
        "side":          "left",
        "rest_pose":     [0, 0, 0, 1.2, 0, 0, 0],
        "arm_joints":    [2, 3, 4, 5, 6, 7, 8],
        "ee_link_index": 10,
        "urdf_path":     "biarm_model/openarm_left.urdf",  # impostare None per disabilitare
        "robopos":       [0, 0, 0],
        "mapsize":       [2.0, 2.0, 2.0],
        "mapoffset":     [0,  0.9, 1],
        "target_color":  [0, 0.4, 1, 1],          # blu
        "cylinder_color":[1, 0.5, 0, 0.35],       # arancione
        "target_start":  [1,  0.75, 0.1],
    },
}

class CHOMPPlanner:

    def __init__(self, num_joints, num_waypoints, dt, r_reg=1e-3, arm_side="right"):
        """Inizializza il pianificatore CHOMP.

        Args:
            num_joints (int): Numero di gradi di libertà (DoF) del robot.
            num_waypoints (int): Numero di punti della traiettoria (inclusi start
              e goal).
            dt (float): Passo temporale tra i waypoint.
            r_reg (float): Termine di regolarizzazione per rendere A definita
              positiva.
            arm_side (str): Seleziona il braccio su cui lavorare, 'right' o 'left'.
        """
        if arm_side not in CONFIGS:
            raise ValueError(f"arm_side must be one of {list(CONFIGS.keys())}, got {arm_side}")

        self.side = arm_side
        self.config = CONFIGS[arm_side]
        self.arm_joints = list(self.config["arm_joints"])
        self.ee_link_index = self.config["ee_link_index"]
        self.urdf_path = self.config["urdf_path"]

        if num_joints != len(self.arm_joints):
            raise ValueError(
                f"num_joints ({num_joints}) does not match selected arm '{arm_side}' joint count ({len(self.arm_joints)})."
            )

        self.num_joints = num_joints
        self.num_waypoints = num_waypoints
        self.dt = dt
        self.r_reg = r_reg

        # Precomputa le matrici di smoothness (differenze finite per accelerazione)
        self.A, self.A_inv = self._compute_smoothness_matrices()

        # PyBullet related (optional) - non connesso di default
        self.physics_client = None
        self.robot_id = None
        self.joint_indices = None
        self.sphere_links = None
        self.obstacle_ids = []
        self.collision_distance = 0.2

    def init_pybullet(self, use_gui=False):
        """Inizializza PyBullet usando il search path standard di pybullet_data."""
        flags = p.GUI if use_gui else p.DIRECT
        self.physics_client = p.connect(flags)
        p.resetSimulation(physicsClientId=self.physics_client)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, 0, physicsClientId=self.physics_client)
        return self.physics_client

    def configure_pybullet(self, robot_id, joint_indices, sphere_links, obstacle_ids=None, collision_distance=None):
        """Configura il robot e i corpi con cui calcolare i gradienti di collisione."""
        self.robot_id = robot_id
        self.joint_indices = list(joint_indices)
        self.sphere_links = list(sphere_links) if sphere_links is not None else []
        self.obstacle_ids = list(obstacle_ids) if obstacle_ids is not None else []
        if collision_distance is not None:
            self.collision_distance = float(collision_distance)

    def _compute_smoothness_matrices(self):
        """Calcola la matrice di smoothness A basata sull'accelerazione e la sua

        inversa.
        """
        N = self.num_waypoints
        # Matrice di differenze finite per l'accelerazione (Central differences)
        K = np.zeros((N, N))

        for i in range(1, N - 1):
            K[i, i - 1] = 1.0
            K[i, i] = -2.0
            K[i, i + 1] = 1.0

        # Start e goal sono fissi, quindi applichiamo vincoli di Dirichlet speculativi
        K[0, 0] = 1.0
        K[-1, -1] = 1.0

        # Matrice A = K^T * K + regolarizzazione per stabilità numerica
        A = np.dot(K.T, K) + self.r_reg * np.eye(N)

        # Inversa per il calcolo del gradiente covariante
        A_inv = np.linalg.inv(A)

        return A, A_inv

    def _compute_functional_gradient(self, xi):
        """Calcola il gradiente liscio (smoothness gradient) della traiettoria.

        $$\\nabla f_{smooth} = A \\cdot \\xi$$
        """
        # Il gradiente di smoothness agisce su ogni giunto indipendentemente
        return np.dot(self.A, xi)

    def _compute_collision_gradient(self, xi):
        """Calcola il gradiente del costo di collisione con PyBullet.

        Ritorna una matrice (num_waypoints x num_joints) contenente il gradiente
        del costo di collisione rispetto alle configurazioni dei giunti.
        """
        grad_collision = np.zeros_like(xi)

        if self.robot_id is None or self.joint_indices is None or self.physics_client is None:
            return grad_collision

        obstacles = self.obstacle_ids or [
            obj for obj in range(p.getNumBodies(physicsClientId=self.physics_client))
            if obj != self.robot_id
        ]

        # Non calcoliamo il gradiente per start (0) e goal (-1) perché sono fissi
        for t in range(1, self.num_waypoints - 1):
            q = xi[t]  # Configurazione corrente dei giunti al tempo t

            for jj, val in zip(self.joint_indices, q):
                p.resetJointState(self.robot_id, int(jj), float(val), physicsClientId=self.physics_client)

            q_list = list(q)
            grad_t = np.zeros(self.num_joints)

            for link_idx in (self.sphere_links or []):
                link_state = p.getLinkState(
                    self.robot_id, int(link_idx), computeLinkVelocity=1,
                    physicsClientId=self.physics_client
                )
                if link_state is None:
                    continue
                link_pos = np.array(link_state[4])

                pts = []
                for obj in obstacles:
                    pts += p.getClosestPoints(
                        bodyA=self.robot_id,
                        bodyB=int(obj),
                        distance=self.collision_distance,
                        linkIndexA=int(link_idx),
                        physicsClientId=self.physics_client
                    )

                for c in pts:
                    posA = np.array(c[5])
                    posB = np.array(c[6])
                    dist = c[8]
                    if dist >= self.collision_distance:
                        continue

                    dir_vec = posA - posB
                    norm = np.linalg.norm(dir_vec)
                    if norm < 1e-6:
                        continue

                    phi = float(self.collision_distance - dist)
                    grad_ws = -(dir_vec / norm) * phi

                    zero_vec = [0.0, 0.0, 0.0]
                    J_lin, _ = p.calculateJacobian(
                        self.robot_id,
                        int(link_idx),
                        [0, 0, 0],
                        q_list,
                        zero_vec,
                        zero_vec,
                        physicsClientId=self.physics_client
                    )[:2]
                    J_lin = np.asarray(J_lin, dtype=float)
                    if J_lin.size == 0:
                        continue

                    grad_joint = J_lin.T.dot(grad_ws)
                    grad_t += grad_joint

            grad_collision[t, :] = grad_t

        return grad_collision

    def optimize(self, q_start, q_goal, num_iterations=100, eta=10.0):
        """Esegue l'ottimizzazione CHOMP.

        Args:
            q_start (ndarray): Configurazione iniziale (dim: num_joints).
            q_goal (ndarray): Configurazione finale (dim: num_joints).
            num_iterations (int): Numero massimo di iterazioni.
            eta (float): Coefficiente di passo per la discesa del gradiente.
        """
        # 1. Inizializzazione della traiettoria (Inizializzazione Lineare tra start e goal)
        xi = np.zeros((self.num_waypoints, self.num_joints))
        for j in range(self.num_joints):
            xi[:, j] = np.linspace(q_start[j], q_goal[j], self.num_waypoints)

        # 2. Ciclo di ottimizzazione
        for iteration in range(num_iterations):
            # Calcola i gradienti nello spazio delle configurazioni
            grad_smooth = self._compute_functional_gradient(xi)
            grad_collision = self._compute_collision_gradient(xi)

            # Gradiente totale del costo
            grad_total = grad_smooth + grad_collision

            # 3. Aggiornamento Covariante: d_xi = A^-1 * grad_total
            # Applichiamo l'inversa di A per scalare il gradiente in modo covariante
            d_xi = np.dot(self.A_inv, grad_total)

            # Mantieni fissi i punti iniziali e finali (il gradiente su di essi deve essere 0)
            d_xi[0, :] = 0.0
            d_xi[-1, :] = 0.0

            # Aggiornamento della traiettoria
            xi = xi - (1.0 / eta) * d_xi

            # Log opzionale per monitorare la convergenza
            # print(f"Iterazione {iteration}: residuo gradiente = {np.linalg.norm(d_xi)}")

        return xi


# --- Esempio di utilizzo teorico ---
if __name__ == "__main__":
    # Robot ipotetico a 3 giunti, traiettoria da 20 waypoint, dt = 0.1
    planner = CHOMPPlanner(num_joints=3, num_waypoints=20, dt=0.1)

    start = np.array([0.0, 0.0, 0.0])
    goal = np.array([1.5, -1.0, 0.5])

    # Calcola la traiettoria ottimizzata
    trajectory = planner.optimize(start, goal, num_iterations=50, eta=5.0)
    print("Traiettoria ottimizzata calcolata con successo!")