
from configs import config
import numpy as np


class ReplayBuffer():
    
    def __init__(self, max_buffer=config.max_buffer, batch_size=config.batch_size):
        self.state = [None] * max_buffer
        self.next_state = [None] * max_buffer
        self.reward = np.zeros([max_buffer], dtype=np.float32)
        self.action = np.zeros([max_buffer], dtype=np.int32)
        self.done = np.zeros([max_buffer], dtype=np.float32)
        self.max_size = max_buffer
        self.cur_ptr = 0
        self.cur_size = 0
        self.batch_size = batch_size
        
        
    def store(self, s, a, r, s1, done):
        self.state[self.cur_ptr] = s
        self.next_state[self.cur_ptr] = s1
        self.reward[self.cur_ptr] = r
        self.action[self.cur_ptr] = a
        self.done[self.cur_ptr] = done
        self.cur_size = min(self.max_size, self.cur_size+1)
        self.cur_ptr = (self.cur_ptr+1)%self.max_size

        
    def sample(self, bs=64):
        idx = np.random.choice(self.cur_size, self.batch_size, replace=False)
        trans = {}
        trans['state'] = [self.state[i] for i in idx]
        trans['next_state'] = [self.next_state[i] for i in idx]
        trans['reward'] = [self.reward[i].item() for i in idx]
        trans['action'] = [self.action[i].item() for i in idx]
        trans['done'] = [self.done[i].item() for i in idx]
        return trans
        
    def __len__(self):
        return self.cur_size