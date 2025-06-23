import numpy as np
import torch
import torch.nn as nn

import transformers

from decision_transformer.models.model import TrajectoryModel
from decision_transformer.models.trajectory_gpt2 import GPT2Model


class DecisionTransformer(TrajectoryModel):

    """
    This model uses GPT to model (Return_1, state_1, action_1, Return_2, state_2, ...)
    """

    def __init__(
            self,
            state_dim,
            act_dim,
            hidden_size=128,
            max_length=None,
            max_ep_len=4096,
            action_tanh=True,
            **kwargs
    ):
        super().__init__(state_dim, act_dim, max_length=max_length)

        self.hidden_size = hidden_size
        config = transformers.GPT2Config(
            vocab_size=1,  # doesn't matter -- we don't use the vocab
            n_embd=hidden_size,
            **kwargs
        )

        # note: the only difference between this GPT2Model and the default Huggingface version
        # is that the positional embeddings are removed (since we'll add those ourselves)
        self.transformer = GPT2Model(config)

        self.embed_timestep = nn.Embedding(max_ep_len, hidden_size)
        self.embed_return = torch.nn.Linear(1, hidden_size)
        self.embed_state = torch.nn.Linear(self.state_dim, hidden_size)
        self.embed_action = torch.nn.Linear(self.act_dim, hidden_size)

        self.embed_ln = nn.LayerNorm(hidden_size)

        # note: we don't predict states or returns for the paper
        self.predict_state = torch.nn.Linear(hidden_size, self.state_dim)
        self.predict_action = nn.Sequential(
            *([nn.Linear(hidden_size, self.act_dim)] + ([nn.Tanh()] if action_tanh else []))
        )
        self.predict_return = torch.nn.Linear(hidden_size, 1)

    def forward(self, states, actions, rewards, returns_to_go, timesteps, attention_mask=None):

        batch_size, seq_length = states.shape[0], states.shape[1]

        if attention_mask is None:
            # attention mask for GPT: 1 if can be attended to, 0 if not
            attention_mask = torch.ones((batch_size, seq_length), dtype=torch.long)

        # embed each modality with a different head
        state_embeddings = self.embed_state(states)
        action_embeddings = self.embed_action(actions)
        returns_embeddings = self.embed_return(returns_to_go)
        time_embeddings = self.embed_timestep(timesteps)

        # time embeddings are treated similar to positional embeddings
        state_embeddings = state_embeddings + time_embeddings
        action_embeddings = action_embeddings + time_embeddings
        returns_embeddings = returns_embeddings + time_embeddings

        # this makes the sequence look like (R_1, s_1, a_1, R_2, s_2, a_2, ...)
        # which works nice in an autoregressive sense since states predict actions
        stacked_inputs = torch.stack(
            (returns_embeddings, state_embeddings, action_embeddings), dim=1
        ).permute(0, 2, 1, 3).reshape(batch_size, 3*seq_length, self.hidden_size)
        stacked_inputs = self.embed_ln(stacked_inputs)

        # to make the attention mask fit the stacked inputs, have to stack it as well
        stacked_attention_mask = torch.stack(
            (attention_mask, attention_mask, attention_mask), dim=1
        ).permute(0, 2, 1).reshape(batch_size, 3*seq_length)

        # we feed in the input embeddings (not word indices as in NLP) to the model
        transformer_outputs = self.transformer(
            inputs_embeds=stacked_inputs,
            attention_mask=stacked_attention_mask,
        )
        x = transformer_outputs['last_hidden_state']

        # reshape x so that the second dimension corresponds to the original
        # returns (0), states (1), or actions (2); i.e. x[:,1,t] is the token for s_t
        x = x.reshape(batch_size, seq_length, 3, self.hidden_size).permute(0, 2, 1, 3)

        # get predictions
        return_preds = self.predict_return(x[:,2])  # predict next return given state and action
        state_preds = self.predict_state(x[:,2])    # predict next state given state and action
        action_preds = self.predict_action(x[:,1])  # predict next action given state

        return state_preds, action_preds, return_preds

    def get_action(self, states, actions, rewards, returns_to_go, timesteps, **kwargs):
        # we don't care about the past rewards in this model

        states = states.reshape(1, -1, self.state_dim)
        actions = actions.reshape(1, -1, self.act_dim)
        returns_to_go = returns_to_go.reshape(1, -1, 1)
        timesteps = timesteps.reshape(1, -1)

        if self.max_length is not None:
            states = states[:,-self.max_length:]
            actions = actions[:,-self.max_length:]
            returns_to_go = returns_to_go[:,-self.max_length:]
            timesteps = timesteps[:,-self.max_length:]

            # pad all tokens to sequence length
            attention_mask = torch.cat([torch.zeros(self.max_length-states.shape[1]), torch.ones(states.shape[1])])
            attention_mask = attention_mask.to(dtype=torch.long, device=states.device).reshape(1, -1)
            states = torch.cat(
                [torch.zeros((states.shape[0], self.max_length-states.shape[1], self.state_dim), device=states.device), states],
                dim=1).to(dtype=torch.float32)
            actions = torch.cat(
                [torch.zeros((actions.shape[0], self.max_length - actions.shape[1], self.act_dim),
                             device=actions.device), actions],
                dim=1).to(dtype=torch.float32)
            returns_to_go = torch.cat(
                [torch.zeros((returns_to_go.shape[0], self.max_length-returns_to_go.shape[1], 1), device=returns_to_go.device), returns_to_go],
                dim=1).to(dtype=torch.float32)
            timesteps = torch.cat(
                [torch.zeros((timesteps.shape[0], self.max_length-timesteps.shape[1]), device=timesteps.device), timesteps],
                dim=1
            ).to(dtype=torch.long)
        else:
            attention_mask = None

        _, action_preds, return_preds = self.forward(
            states, actions, None, returns_to_go, timesteps, attention_mask=attention_mask, **kwargs)

        return action_preds[0,-1]


class DecisionTransformerAgent(nn.Module):
    """Minimal Decision Transformer agent wrapper used by the training scripts."""

    def __init__(
        self,
        state_dim: int,
        act_dim: int,
        context_len: int = 20,
        n_layers: int = 2,
        n_heads: int = 2,
        hidden_size: int = 128,
        dropout: float = 0.1,
        gamma: float = 0.99,
        device: str = "cpu",
        grad_steps: int = 1,
        normalize_obs: bool = False,
        normalize_reward: bool = False,
    ) -> None:
        super().__init__()

        self.device = device
        self.gamma = gamma
        self.grad_steps = max(1, grad_steps)
        self._grad_counter = 0
        self.normalize_obs = normalize_obs
        self.normalize_reward = normalize_reward

        # Decision Transformer model from above
        self.model = DecisionTransformer(
            state_dim=state_dim,
            act_dim=act_dim,
            hidden_size=hidden_size,
            max_length=context_len,
            n_layer=n_layers,
            n_head=n_heads,
            n_positions=context_len,
            resid_pdrop=dropout,
            attn_pdrop=dropout,
        ).to(device)

    def forward(self, *args, **kwargs):
        return self.model(*args, **kwargs)

    def get_action(self, state, device=None, deterministic=False):
        """Return an action for a single environment state."""
        device = device or self.device
        state = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)

        # pass zeroed placeholders for action/return history as this implementation
        # only considers the current state
        dummy_act = torch.zeros_like(state[:, :self.model.act_dim])
        dummy_ret = torch.zeros((1, 1), device=device)
        timestep = torch.zeros((1, 1), dtype=torch.long, device=device)

        with torch.no_grad():
            action_pred = self.model.get_action(state, dummy_act, None, dummy_ret, timestep)

        if deterministic:
            return torch.argmax(action_pred).item()
        probs = torch.softmax(action_pred, dim=-1)
        return torch.multinomial(probs, num_samples=1).item()

    def train_step(self, batch, optimizer) -> float:
        """Perform a single training step using a mini-batch of transitions.
        Handles optional observation/reward normalisation and gradient accumulation."""
        states, actions, rewards, next_states, dones = zip(*batch)
        states = torch.tensor(states, dtype=torch.float32, device=self.device)
        actions = torch.tensor(actions, dtype=torch.long, device=self.device)
        rewards = torch.tensor(rewards, dtype=torch.float32, device=self.device)
        next_states = torch.tensor(next_states, dtype=torch.float32, device=self.device)
        dones = torch.tensor(dones, dtype=torch.float32, device=self.device)

        if self.normalize_obs:
            states = (states - states.mean(dim=0)) / (states.std(dim=0) + 1e-8)
            next_states = (next_states - next_states.mean(dim=0)) / (next_states.std(dim=0) + 1e-8)
        if self.normalize_reward:
            rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-8)

        # Q-learning style update using the model as a simple Q-network
        q_values = self.model.predict_action(
            self.model.embed_state(states) + self.model.embed_timestep(torch.zeros_like(actions.unsqueeze(1)))
        )
        next_q_values = self.model.predict_action(
            self.model.embed_state(next_states) + self.model.embed_timestep(torch.zeros_like(actions.unsqueeze(1)))
        ).detach()

        target = rewards + self.gamma * (1 - dones) * next_q_values.max(dim=1).values
        current = q_values.gather(1, actions.view(-1, 1)).squeeze()

        loss_fn = nn.MSELoss()
        loss = loss_fn(current, target) / self.grad_steps

        if self._grad_counter == 0:
            optimizer.zero_grad()
        loss.backward()
        self._grad_counter += 1
        if self._grad_counter % self.grad_steps == 0:
            optimizer.step()
            optimizer.zero_grad()
            self._grad_counter = 0

        return loss.item() * self.grad_steps

    def save(self, path: str) -> None:
        """Save model parameters to ``path``."""
        torch.save(self.state_dict(), path)

