import numpy as np


class PinholeCamera:

    def __init__(self, fx, fy, cx, cy, k1=0.0, k2=0.0, p1=0.0, p2=0.0):
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy
        self.d = [k1, k2, p1, p2]

    def distortion(self, p_u):
        k1 = self.d[0]
        k2 = self.d[1]
        p1 = self.d[2]
        p2 = self.d[3]

        d_u = np.zeros_like(p_u)
        mx2_u = p_u[:,0] * p_u[:,0]
        my2_u = p_u[:,1] * p_u[:,1]
        mxy_u = p_u[:,0] * p_u[:,1]
        rho2_u = mx2_u + my2_u
        rad_dist_u = k1 * rho2_u + k2 * rho2_u * rho2_u

        d_u[:,0] = p_u[:,0] * rad_dist_u + 2.0 * p1 * mxy_u + p2 * (rho2_u + 2.0 * mx2_u)
        d_u[:,1] = p_u[:,1] * rad_dist_u + 2.0 * p2 * mxy_u + p1 * (rho2_u + 2.0 * my2_u)

        return d_u

    def liftProjective(self, p):
        m_inv_K11 = 1.0 / self.fx
        m_inv_K13 = -self.cx / self.fx
        m_inv_K22 = 1.0 / self.fy
        m_inv_K23 = -self.cy / self.fy

        m_d = np.zeros_like(p)
        m_u = np.zeros_like(p)
        m_d[:,0] = m_inv_K11 * p[:,0] + m_inv_K13
        m_d[:,1] = m_inv_K22 * p[:,1] + m_inv_K23

        n = 8
        d_u = self.distortion(m_d)
        m_u[:,0] = m_d[:,0] - d_u[:,0]
        m_u[:,1] = m_d[:,1] - d_u[:,1]

        for _ in range(n - 1):
            d_u = self.distortion(m_u)
            m_u[:, 0] = m_d[:, 0] - d_u[:, 0]
            m_u[:, 1] = m_d[:, 1] - d_u[:, 1]

        return m_u


class EquidistantCamera:
    def __init__(self,mu,mv,u0,v0,k2,k3,k4,k5):
        self.mu = mu
        self.mv = mv
        self.u0 = u0
        self.v0 = v0
        self.k2 = k2
        self.k3 = k3
        self.k4 = k4
        self.k5 = k5
        self.m_inv_K11 = 1.0 / self.mu
        self.m_inv_K13 = -self.u0 / self.mu
        self.m_inv_K22 = 1.0 / self.mv
        self.m_inv_K23 = -self.v0 / self.mv
        self.init_Parameters()

    def init_Parameters(self):
        self.tol = 1e-10
        self.npow = 9
        if self.k5 == 0.0:
            self.npow -= 2
        if self.k4 == 0.0:
            self.npow -= 2
        if self.k3 == 0.0:
            self.npow -= 2
        if self.k2 == 0.0:
            self.npow -= 2
        self.A = np.zeros((self.npow, self.npow))
        self.A[1:, :-1] = np.eye(self.npow - 1)
        self.coeffs = np.zeros(self.npow+1)
        self.coeffs[1] = 1.0
        if self.npow >=3 :
            self.coeffs[3] = self.k2
        if self.npow >=5 :
            self.coeffs[5] = self.k3
        if self.npow >=7 :
            self.coeffs[7] = self.k4
        if self.npow >=9 :
            self.coeffs[9] = self.k5

    def backprojectSymmetric(self, p_u):
        p_u_norm = np.linalg.norm(p_u)
        if (p_u_norm < 1e-10):
            phi = 0.0
        else:
            phi = np.arctan2(p_u[1], p_u[0])
        self.coeffs[0] = -p_u_norm
        self.A[:, -1] = -self.coeffs[:self.npow] / self.coeffs[self.npow]
        eigval, _ = np.linalg.eig(self.A)
        thetas = [eigval[i].real for i in range(len(eigval)) if abs(eigval[i].imag) <= self.tol and eigval[i].real >= -self.tol]
        if not thetas:
            theta = p_u_norm
        else:
            theta = min(thetas)
        P = np.zeros(3)
        P[0] = np.sin(theta) * np.cos(phi)
        P[1] = np.sin(theta) * np.sin(phi)
        P[2] = np.cos(theta)
        return P

    def liftProjective(self, p):
        p_u = np.zeros_like(p)
        m_u = np.zeros_like(p)
        p_u[:, 0] = self.m_inv_K11 * p[:, 0] + self.m_inv_K13
        p_u[:, 1] = self.m_inv_K22 * p[:, 1] + self.m_inv_K23
        for i in range(p_u.shape[0]):
            P = self.backprojectSymmetric(p_u[i,:])
            m_u[i,0] = P[0] / P[2]
            m_u[i,1] = P[1] / P[2]
        return m_u












