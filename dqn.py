import os
import random
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from datetime import datetime
from game.flappy_bird import GameState
from springc_utils import *
from replay import ReplayBuffer
from configs import config
from torch.utils.tensorboard import SummaryWriter
import torch.nn.functional as F

device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")


def totensor(r, dtype=torch.float32):
    if isinstance(r, np.ndarray):
        return torch.from_numpy(r).to(device=device, dtype=dtype)
    if isinstance(r, list):
        return torch.from_numpy(np.asarray(r)).to(device=device, dtype=dtype)
    if isinstance(r, torch.Tensor):
        return r.to(device)
    raise ValueError(f"类型不是我想的这三种，当前类型:{type(r)}.")


def tonumpy(a):
    if isinstance(a, torch.Tensor):
        return a.detach().cpu().numpy()


def image_to_tensor(image):
    image_tensor = image.transpose(2, 0, 1)
    image_tensor = image_tensor.astype(np.float32)
    image_tensor /= 255
    image_tensor = torch.from_numpy(image_tensor)
    image_tensor = image_tensor.to(device)
    return image_tensor


def resize_and_bgr2gray(image):
    image = image[0:288, 0:404]
    image_data = cv2.cvtColor(cv2.resize(image, (84, 84)), cv2.COLOR_BGR2GRAY)
    image_data[image_data > 0] = 255
    image_data = np.reshape(image_data, (84, 84, 1))
    return image_data




class DQNet(nn.Module):

    def __init__(self):
        super(DQNet, self).__init__()

        self.number_of_actions = 2
        self.gamma = 0.99
        self.final_epsilon = 0.0001
        self.initial_epsilon = 0.1
        self.number_of_iterations = 2000000
        self.replay_memory_size = 10000

        self.conv1 = nn.Conv2d(4, 32, 8, 4)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(32, 64, 4, 2)
        self.relu2 = nn.ReLU(inplace=True)
        self.conv3 = nn.Conv2d(64, 64, 3, 1)
        self.relu3 = nn.ReLU(inplace=True)
        self.fc4 = nn.Linear(3136, 512)
        self.relu4 = nn.ReLU(inplace=True)
        self.fc5 = nn.Linear(512, self.number_of_actions)

    def forward(self, x):
        out = self.conv1(x)
        out = self.relu1(out)
        out = self.conv2(out)
        out = self.relu2(out)
        out = self.conv3(out)
        out = self.relu3(out)
        out = out.view(out.size()[0], -1)
        out = self.fc4(out)
        out = self.relu4(out)
        out = self.fc5(out)

        return out


class DQN_Agent():
    
    def __init__(self):
        super().__init__()
        self.minmal_data_size = config.minmal_data_size
        self.eps = -1
        self.gamma = config.gamma
        self.main_net = DQNet().to(device)
        self.target_net = DQNet().to(device)
        self.sync_paramters()
        self.replay = ReplayBuffer()
        self.optmizer = torch.optim.Adam(self.main_net.parameters(), lr=config.lr)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer=self.optmizer, T_max=config.T_max, eta_min=config.min_lr)
        self.freq_update_params = config.freq_update_params
        TIMESTAMP = "{0:%Y-%m-%dT%H-%M-%S/}".format(datetime.now())
        self.writer = SummaryWriter(log_dir=f"runs/DQN_example/{TIMESTAMP}")  # TensorBoard writer
        self.game_state = GameState()
        self.score_max = 0
        self.step_action = torch.zeros([config.n_actions], dtype=torch.float32)


    def preprocess(self, x):
        x = cv2.resize(x, (config.resize_w, config.resize_h))
        x = x.astype(np.float32)
        x /= 255.0
        x = np.transpose(x, (2, 0, 1))
        x = totensor(x)[None]
        return x
    
    def sync_paramters(self):
        self.target_net.load_state_dict(self.main_net.state_dict())
        
    def take_action(self, x):
        if np.random.uniform()<self.eps:
            a = np.random.randint(config.n_actions)
        else:
            with torch.no_grad():
                a = self.main_net(x)[0].argmax().item()
        return a
    
    def reset(self):
        self.score = 0
        self.loss = []
        self.trans = []
        self.state, self.next_state = None, None
        self.is_playing = False
        self.env.sd.reset()

    def do_stop(self):
        self.writer.add_scalar("Loss/episode", np.asarray(self.loss).mean(), self.n_episode)
        self.writer.add_scalar("Score/score", self.score, self.n_episode)
        self.reset()

    def _gen_step_action(self, a):
        self.step_action *= 0
        self.step_action[a] = 1
        return self.step_action
    
    def _dopreprocess(self, image_data):
        image_data = resize_and_bgr2gray(image_data)
        image_data = image_to_tensor(image_data)
        return image_data


    def train_dqn(self):
        print("START TRAIN...")
        self.main_net.train()
        self.target_net.eval()

        image_data, _, _ = self.game_state.frame_step(self._gen_step_action(0))
        image_data = self._dopreprocess(image_data)
        state = torch.cat((image_data, image_data, image_data, image_data), dim=0)[None]

        # initialize epsilon value
        iteration = 0
        epsilon_decrements = np.linspace(self.main_net.initial_epsilon, self.main_net.final_epsilon, self.main_net.number_of_iterations)
        loss_total = []
        reward_total = 0
        n_episode = 0
        update_n = 0
        while iteration < self.main_net.number_of_iterations:
            self.eps = epsilon_decrements[iteration]
            a = self.take_action(state)
            image_data_1, reward, terminal = self.game_state.frame_step(self._gen_step_action(a))
            image_data_1 = self._dopreprocess(image_data_1)
            state_1 = torch.cat((state[0, 1:, :, :], image_data_1), dim=0)[None]
            self.replay.store(state, a, reward, state_1, terminal)
            if len(self.replay) > self.minmal_data_size:
                loss = self.update_model()
                update_n += 1
                reward_total += reward
                loss_total.append(loss)
                if update_n % config.freq_update_params:
                    self.sync_paramters()

            if terminal:
                avg_loss = np.asarray(loss_total).mean()
                self.writer.add_scalar("Loss/episode", avg_loss, n_episode)
                self.writer.add_scalar("Score/episode", self.game_state.score, n_episode)
                self.writer.add_scalar("Reward/episode", reward_total, n_episode)
                n_episode += 1
                loss_total = []
                reward_total = 0
            

            state = state_1
            iteration += 1

            if iteration % 25000 == 0:
                torch.save(self.main_net, "pretrained_model/current_model_" + str(iteration) + ".pth")


        self.writer.close()


    
    def _compute_dqn_loss(self):
        trans = self.replay.sample() 
        state, next_state, reward, action, done = trans['state'], trans['next_state'], trans['reward'], trans['action'], trans['done']
        state       = torch.cat(state, dim=0)
        next_state  =  torch.cat(next_state, dim=0)
        reward      = totensor(reward, torch.float32)
        action      = totensor(action, torch.long)
        done        = totensor(done, torch.float32)

        with torch.no_grad():
            target_action = self.main_net(next_state).argmax(dim=1, keepdim=True)
            next_q_value = self.target_net(next_state).gather(1, target_action)
        target = reward + self.gamma * next_q_value[:, 0] * (1-done)
        
        pred = self.main_net(state).gather(1, action.reshape(-1, 1))
        loss = F.smooth_l1_loss(pred, target.reshape(-1, 1))
        return loss

    def update_model(self):
        loss = self._compute_dqn_loss()
        self.optmizer.zero_grad()
        loss.backward()
        self.optmizer.step()
        return loss.item()
        

    
def main():
    agent = DQN_Agent()
    try:
        agent.train_dqn()
    except KeyboardInterrupt:
        print("\n采集停止，退出程序。")



main()