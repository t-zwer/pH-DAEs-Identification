from helper_functions import *
T = 1.
steps = 1000
h = T / steps
t_vec = np.linspace(0, T, steps + 1) # t_0,t_1,...,t_steps
M = 2
u = input_u(t_vec,T,steps,M)
u_test = input_u_test(t_vec,T,steps,M)
N = 5
rT = 4

fix_seed = 10
fix_seed2 = 20
# reference (test) system 
JT, RT, BT, xd0T = initialize_reference_data(N,M,rT,fix_seed) 
x_ref, y_ref, _ , _ = solve_forward(JT,RT,BT,xd0T,rT,u,N,steps,h)
_, R_test_ref, _ , _ = solve_forward(JT,RT,BT,xd0T,rT,u_test,N,steps,h) # cross-validation

# initial values
r=4
v_init = -1 + 2*np.random.rand(2*N**2+M*N+r)
K, L, B, xd0 = vec_to_w(v_init,N,M)

v_init = w_to_vec(K,L,B,xd0)
lam, v_ref = 0, None
stats = {"calls": 0, "singular": 0, "sigma_min": []}

eps = 1e-6
v0 = v_init
np.random.seed(fix_seed2)
d = -1 + 2*np.random.rand(v0.size)
d /= np.linalg.norm(d)
fd = (J_func(v0 + eps*d,r,y_ref,v_ref,lam,u,N,M,steps,h,stats) - J_func(v0 - eps*d,r,y_ref,v_ref,lam,u,N,M,steps,h,stats)) / (2*eps)
error = abs(gradJ_func(v0,r,y_ref,None,0,u,N,M,steps,h,stats) @ d - fd) / abs(fd)
print(f"the relative difference between the directional derivative and the finite difference:{error:.2e}")

error2 = sp.optimize.check_grad(J_func,gradJ_func,v_init,r,y_ref,v_ref,lam,u,N,M,steps,h,stats)/np.linalg.norm(gradJ_func(v0,r,y_ref,None,0,u,N,M,steps,h,stats))
print(f"relative error: {error2:.2e}")