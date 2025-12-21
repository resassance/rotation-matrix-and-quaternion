import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
import quaternion
from math import cos, sin, radians, sqrt, acos, atan, asin
import math

class Matrix3f():
    def __init__(
        self,
        angle_rad: float = None,
        angle_grad: float = None,
        matrix: np.array = None,
        fill: float = None,
        diag_fill: float = None 
    ) -> None:
        if angle_grad:
            angle_rad = radians(angle_grad)
        if angle_rad:
            self.matrix = np.array([
                [cos(angle_rad), -sin(angle_rad), 0.],
                [sin(angle_rad),  cos(angle_rad), 0.],
                [0.,              0.,             1.]])
        elif matrix is not None:
            self.matrix = np.array(matrix)
        elif fill:
            self.matrix = np.array([[fill, fill, fill], 
                                    [fill, fill, fill], 
                                    [fill, fill, fill]])
        elif diag_fill:
            self.matrix = np.array([[diag_fill, 0, 0], 
                                    [0, diag_fill, 0], 
                                    [0, 0, diag_fill]])
        else:
            self.matrix = np.array(
                [[1., 0., 0.],
                 [0., 1., 0.],
                 [0., 0., 1.]])

    def colmul (self, col_x, col_y, col_z):
        col = np.array([col_x, col_y, col_z])
        # print("inside colmul")
        res = self.matrix @ col
        return res

def rotMByVecAndAngle (angle, vx, vy, vz):
    length = np.sqrt(vx * vx + vy * vy + vz * vz)
    vx, vy, vz = vx / length, vy / length, vz / length
    mas = np.zeros((3,3))
    c, s = np.cos(angle), np.sin(angle)
    t = 1 - c
    mas[0,0] = t*vx*vx + c
    mas[0,1] = t*vx*vy - vz*s
    mas[0,2] = t*vx*vz + vy*s
    mas[1,0] = t*vx*vy + vz*s
    mas[1,1] = t*vy*vy + c
    mas[1,2] = t*vy*vz - vx*s
    mas[2,0] = t*vx*vz - vy*s
    mas[2,1] = t*vy*vz + vx*s
    mas[2,2] = t*vz*vz + c
    return Matrix3f(matrix = mas)

def rotMByTBAngles(alpha, beta, gamma):
    ca, sa = np.cos(alpha), np.sin(alpha)
    cb, sb = np.cos(beta), np.sin(beta)
    cg, sg = np.cos(gamma), np.sin(gamma)
    
    R = [[cg*cb, cg*sb*sa - sg*ca, cg*sb*ca + sg*sa],
         [sg*cb, sg*sb*sa + cg*ca, sg*sb*ca - cg*sa],
         [-sb,   cb*sa,            cb*ca]]
    return Matrix3f(matrix = R)

def start_visualization():
    points = np.array([[-1,-1,-1], [1,-1,-1], [1,1,-1], [-1,1,-1],
                       [-1,-1,1],  [1,-1,1],  [1,1,1],  [-1,1,1]])
    edges = [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]]

    fig = plt.figure(figsize=(10, 8))
    plt.subplots_adjust(bottom=0.25)
    ax = fig.add_subplot(111, projection='3d')

    def draw_scene(alpha, beta, gamma):
        ax.clear()
        ax.set_xlim(-2, 2); ax.set_ylim(-2, 2); ax.set_zlim(-2, 2)
        ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')

        m_obj = rotMByTBAngles(alpha, beta, gamma)
        q = quaternion.from_rotation_matrix(m_obj.matrix)
        rotated = np.array([m_obj.colmul(p[0], p[1], p[2]) for p in points])

        ax.scatter(rotated[:, 0], rotated[:, 1], rotated[:, 2], color='r')
        for e in edges:
            p1, p2 = rotated[e[0]], rotated[e[1]]
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]], color='b')

        text = f"Quaternion:\nw: {q.w:.3f}\nx: {q.x:.3f}\ny: {q.y:.3f}\nz: {q.z:.3f}"
        ax.text2D(0.05, 0.95, text, transform=ax.transAxes, bbox=dict(facecolor='white', alpha=0.7))

    ax_a = plt.axes([0.25, 0.12, 0.65, 0.03])
    ax_b = plt.axes([0.25, 0.08, 0.65, 0.03])
    ax_g = plt.axes([0.25, 0.04, 0.65, 0.03])

    s_a = Slider(ax_a, 'Alpha (X)', 0, 360, valinit=0, valfmt='%d°')
    s_b = Slider(ax_b, 'Beta (Y)',  0, 360, valinit=0, valfmt='%d°')
    s_g = Slider(ax_g, 'Gamma (Z)', 0, 360, valinit=0, valfmt='%d°')

    def update(val):
        draw_scene(np.radians(s_a.val), np.radians(s_b.val), np.radians(s_g.val))
        fig.canvas.draw_idle()

    s_a.on_changed(update); s_b.on_changed(update); s_g.on_changed(update)
    draw_scene(0, 0, 0)
    plt.show()

if __name__ == "__main__":
    start_visualization()