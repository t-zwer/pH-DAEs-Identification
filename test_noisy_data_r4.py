from helper_functions import *
import time

T = 1.
steps = 1000
h = T / steps
t_vec = np.linspace(0, T, steps + 1) # t_0,t_1,...,t_steps
M = 2
u = input_u(t_vec,T,steps,M)
u_test = input_u_test(t_vec,T,steps,M)
N = 5
rT = 4
fix_seed = 20

# reference (test) system 
JT, RT, BT, xd0T = initialize_reference_data(N,M,rT,fix_seed) 
x_ref, y_ref, _ , _ = solve_forward(JT,RT,BT,xd0T,rT,u,N,steps,h)
_, R_test_ref, _ , _ = solve_forward(JT,RT,BT,xd0T,rT,u_test,N,steps,h) # cross-validation

# initial values; in the loop, we only need to change r and xd0 to the first r components
K, L, B, xd0_N = initialize_for_optimization(N,M,N,fix_seed)
J, R = K - K.T, L @ L.T

results = {}
maxGradSteps = 600
r = 4

for delta in [0,0.01,0.05] :   # test different noise level 
    print(f"delta =  {delta}")
    y_ref_noisy = add_noise(y_ref,delta,fix_seed)
    xd0 = xd0_N[:r]
    _, y_initial,_,_ = solve_forward(J,R,B,xd0,r,u,N,steps,h)
    v_init = w_to_vec(K,L,B,xd0)

    start = time.perf_counter()
    #Jopt, Ropt, Bopt, xd0opt, cost_vec = nonlinear_CG(v_init,r,y_ref,u,maxGradSteps,N,M,steps,h,v_ref=None,lam=0,print_cost=100)
    Jopt, Ropt, Bopt, xd0opt, cost_vec = run_minimize(v_init,r,y_ref_noisy,u,N,M,steps,h,maxGradSteps,flag_sigma=True,v_ref=None,lam=0,gtol=0,ftol=0)
    end = time.perf_counter()
    CPU_time = end - start
    print(f"CPU time:{CPU_time}s")

    print("_____")
    _, y_opt, _, _ = solve_forward(Jopt,Ropt,Bopt,xd0opt,r,u,N,steps,h)
    _, R_test_opt, _, _ = solve_forward(Jopt,Ropt,Bopt,xd0opt,r,u_test,N,steps,h)

    results[delta] = {
        "cost": cost_vec,
        "y_opt": y_opt,
        "y_initial": y_initial,
        "R_test": R_test_opt,
        "time": CPU_time,
        "cost_first": cost_vec[0],
        "cost_last": cost_vec[-1],
    }

filename = "ex4"
plot_cost(results,-1,filename,variable=r"$\delta$")
plot_results1(t_vec,results,y_ref,R_test_ref,rT,filename,variable=r"$\delta$")
log_noisy(results,R_test_ref,h)
