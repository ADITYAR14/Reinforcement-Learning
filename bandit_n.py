import random
def n_armed_bandit(true_means,eps,steps):
    num_arms=len(true_means)
    Q=[0.0]*num_arms
    N=[0]*num_arms
    rewards=[]
    for i in range(steps):
        if random.random()<eps:
            a=random.randint(0,num_arms-1)
        else:
            a=max(range(num_arms),key= lambda x:Q[x])
        r=random.gauss(true_means[a],1)
        N[a]+=1
        Q[a]+= (r - Q[a]) / N[a]
        rewards.append(r)
    best_arm=true_means.index(max(true_means))
    return rewards,Q,N
rewards, Q, N, best_arm = n_armed_bandit([1.2,0.8,1.5], 0.1, 500)
print("True best arm:", best_arm)
print("Estimated Q:", Q)
