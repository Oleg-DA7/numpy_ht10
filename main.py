import gymnasium as gym
import numpy as np

# 1. Завантажуємо середовище FrozenLake-v1
env = gym.make("FrozenLake-v1", is_slippery=False)

# Параметри
gamma = 0.99  # Фактор дисконтування

# Ініціалізація розмірів
n_states = env.observation_space.n
n_actions = env.action_space.n

# 2. Функція для оцінки політики (Policy Evaluation)
def compute_value_function(policy, env, gamma):
    V = np.zeros(n_states)
    P = env.unwrapped.P  # Початковий стан ймовірностей переходів

    theta = 1e-20  # Поріг для зупинки
    while True:
        delta = 0
        for s in range(n_states):
            v_old = V[s]
            a = policy[s]
            v_new = 0
            # Обчислюємо цінність для дії, заданої політикою
            for prob, next_state, reward, done in P[s][a]:
                v_new += prob * (reward + gamma * V[next_state])
            V[s] = v_new
            delta = max(delta, abs(v_old - V[s]))
        if delta < theta:
            break
    return V

# 3. Функція ітерації за політиками (Policy Iteration)
def policy_iteration(env, gamma=0.99):
    # Ініціалізація випадкової політики
    policy = np.random.randint(0, n_actions, n_states)
    P = env.unwrapped.P # Початковий стан ймовірностей переходів
    
    while True:
        # Оцінка поточної політики (Policy Evaluation)
        V = compute_value_function(policy, env, gamma)
        
        # Покращення політики (Policy Improvement)
        policy_stable = True
        for s in range(n_states):
            old_action = policy[s]
            
            # Обчислюємо Q-цінність для кожної дії
            action_values = np.zeros(n_actions)
            for a in range(n_actions):
                for prob, next_state, reward, done in P[s][a]:
                    action_values[a] += prob * (reward + gamma * V[next_state])
            
            # Вибираємо найкращу дію для поточного стану
            best_action = np.argmax(action_values)
            policy[s] = best_action
            
            # Перевіряємо, чи змінилася політика
            if old_action != policy[s]:
                policy_stable = False
        
        # Якщо політика стабільна, виходимо з циклу
        if policy_stable:
            return policy, V

# 4. Функція для візуалізації політики
def show_render(env, policy):
    env_render = gym.make("FrozenLake-v1", render_mode="human", is_slippery=False)
    state = env_render.reset()[0]
    env_render.render()
    done = False
    
    total_reward = 0
    while not done:
        action = policy[state]
        state, reward, done, truncated, info = env_render.step(action)
        env_render.render()
        total_reward += reward
        if done:
            break
    env_render.close()
    print(f"\nЗагальна винагорода за епізод: {total_reward}")


if __name__ == "__main__":
    # Виконуємо ітерацію за політиками
    optimal_policy, optimal_V = policy_iteration(env, gamma)
    
    # Виводимо результати
    print("Оптимальна ціннісна функція:")
    print(optimal_V)
    print("\nОптимальна політика (0 = ліворуч, 1 = вниз, 2 = вправо, 3 = вгору):")
    print(optimal_policy)
    
    # Візуалізуємо оптимальну політику
    show_render(env, optimal_policy)