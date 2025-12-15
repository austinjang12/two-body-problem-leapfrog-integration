import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  

G = 4 * np.pi**2 

def accelerations(positions, masses, eps=1e-4):
    N = positions.shape[0]
    acc = np.zeros_like(positions)
    for i in range(N):
        r = positions - positions[i]
        dist2 = np.sum(r**2, axis=1) + eps**2
        inv_r3 = np.where(dist2 > 0, dist2**-1.5, 0.0)
        a = G * (masses[:, None] * r) * inv_r3[:, None]
        a[i] = 0.0  
        acc[i] = a.sum(axis=0)
    return acc

def leapfrog(positions, velocities, masses, dt, steps, eps=1e-4):
    N = positions.shape[0]
    X = np.zeros((steps+1, N, 2))
    V = np.zeros((steps+1, N, 2))
    X[0], V[0] = positions.copy(), velocities.copy()
    
    a = accelerations(X[0], masses, eps)
    v_half = V[0] + 0.5 * dt * a
    
    for n in range(steps):
        X[n+1] = X[n] + dt * v_half
        a_new = accelerations(X[n+1], masses, eps)
        v_half = v_half + dt * a_new
        V[n+1] = v_half - 0.5 * dt * a_new 
    
    return X, V

m1 = 1.0      
m2 = 3e-6      
masses = np.array([m1, m2])

a = 1.0      

M = m1 + m2
r1 = a * m2 / M   
r2 = a * m1 / M   

G = 4 * np.pi**2  
omega = np.sqrt(G * M / a**3)

v1 = omega * r1
v2 = omega * r2

positions0 = np.array([[-r1, 0.0],
                       [ r2, 0.0]])

velocities0 = np.array([[ 0.0, +v1],
                        [ 0.0, -v2]])

years = 2.0
dt = 0.001
steps = int(years / dt)

X, V = leapfrog(positions0, velocities0, masses, dt, steps)

#################################################################################################
#each 500 steps
for n in range(0, steps+1, 500):
    t = n * dt
    pos = X[n,1]   
    vel = V[n,1]   
    print(f"t = {t:.3f} yr | r = ({pos[0]:.6f}, {pos[1]:.6f}) AU | "
          f"v = ({vel[0]:.6f}, {vel[1]:.6f}) AU/yr | "
          )

plt.figure(figsize=(6,6))
plt.plot(X[:,0,0], X[:,0,1], marker='.', linestyle='none', markersize=1, label='Sun')
plt.plot(X[:,1,0], X[:,1,1], label='Earth path')
plt.scatter([X[0,0,0]], [X[0,0,1]])
plt.gca().set_aspect('equal', adjustable='box')
plt.xlabel('x (AU)')
plt.ylabel('y (AU)')
plt.title('Sun–Earth Orbit (Leapfrog, AU/yr/Msun units)')
plt.legend()
plt.show()


t = np.linspace(0, steps*dt, steps+1)  # time in years

fig = plt.figure(figsize=(10,7))
ax = fig.add_subplot(111, projection='3d')

ax.plot(X[:,0,0], X[:,0,1], t, label='Body 1 (Sun-like)', color='orange')
ax.plot(X[:,1,0], X[:,1,1], t, label='Body 2 (Earth-like)', color='blue')

ax.set_xlabel('x (AU)')
ax.set_ylabel('y (AU)')
ax.set_zlabel('time (yr)')
ax.set_title('3D Orbits vs Time')
ax.legend()
plt.show()

