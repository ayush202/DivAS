import torch
import torch.nn as nn
import torch.nn.functional as F

from encoding import get_encoder
from activation import trunc_exp
from .renderer import NeRFRenderer

class MLP(nn.Module):
    def __init__(self, dim_in, dim_out, dim_hidden, num_layers, bias=True):
        super().__init__()
        self.dim_in = dim_in
        self.dim_out = dim_out
        self.dim_hidden = dim_hidden
        self.num_layers = num_layers

        net = []
        for l in range(num_layers):
            net.append(nn.Linear(self.dim_in if l == 0 else self.dim_hidden, self.dim_out if l == (num_layers - 1) else self.dim_hidden, bias=bias))
        
        self.net = nn.ModuleList(net)

    def forward(self, x):
        for l in range(self.num_layers):
            x = self.net[l](x)
            if l != self.num_layers - 1:
                x = F.relu(x, inplace=True)
        
        return x

class NeRFNetwork(NeRFRenderer):
    def __init__(self,
                 encoding="hashgrid",
                 encoding_dir="sphere_harmonics",
                 encoding_bg="hashgrid",
                 num_layers=2,
                 hidden_dim=64,
                 geo_feat_dim=15,
                 num_layers_color=3,
                 hidden_dim_color=64,
                 num_layers_bg=2,
                 hidden_dim_bg=64,
                 bound=1,
                 is_fp16=False,
                 opt=None,
                 #Segmentation stuff
                 freeze_nerf=False,
                 log_gradients=False,
                 **kwargs,
                 ):
        super().__init__(opt=opt, bound=bound, **kwargs)

        self.cuda_ray = opt.cuda_ray
        self.contract = opt.contract if hasattr(opt, 'contract') else False
        #Proposal network (Based on SANeRF-HQ)
        if not self.cuda_ray:
            self.prop_encoders = nn.ModuleList()
            self.prop_mlp = nn.ModuleList()

            #First proposal network: very coarse
            prop0_encoder, prop0_in_dim = get_encoder("hashgrid", input_dim=3, level_dim=2, num_levels=5, log2_hashmap_size=17, desired_resolution=128)
            prop0_mlp = MLP(prop0_in_dim, 1, 16, 2, bias=False)
            self.prop_encoders.append(prop0_encoder)
            self.prop_mlp.append(prop0_mlp)

            prop1_encoder, prop1_in_dim = get_encoder("hashgrid", input_dim=3, level_dim=2, num_levels=5, log2_hashmap_size=17, desired_resolution=256)
            prop1_mlp = MLP(prop1_in_dim, 1, 16, 2, bias=False)
            self.prop_encoders.append(prop1_encoder)
            self.prop_mlp.append(prop1_mlp)


        # sigma network
        self.num_layers = num_layers if not self.contract else (num_layers + 1)
        self.hidden_dim = hidden_dim
        self.geo_feat_dim = geo_feat_dim
        #print(f'Inside network_mine file self.bound {self.bound} opt.bound {opt.bound}')

        if self.cuda_ray:
            self.encoder, self.in_dim = get_encoder(encoding, desired_resolution=2048 * self.bound, num_levels=8, level_dim=4, log2_hashmap_size=19, is_fp16=is_fp16)
        else:
            self.encoder, self.in_dim = get_encoder(encoding, desired_resolution=2048 * self.bound, num_levels=16, level_dim=2, log2_hashmap_size=19, is_fp16=is_fp16)

        sigma_net = []
        for l in range(self.num_layers):
            if l == 0:
                in_dim = self.in_dim
            else:
                in_dim = hidden_dim
            
            if l == self.num_layers - 1:
                out_dim = 1 + self.geo_feat_dim # 1 sigma + 15 SH features for color
            else:
                out_dim = hidden_dim
            
            sigma_net.append(nn.Linear(in_dim, out_dim, bias=False))

        self.sigma_net = nn.ModuleList(sigma_net)

        # color network
        self.num_layers_color = num_layers_color        
        self.hidden_dim_color = hidden_dim_color
        self.encoder_dir, self.in_dim_dir = get_encoder(encoding_dir)
        
        color_net =  []
        for l in range(num_layers_color):
            if l == 0:
                in_dim = self.in_dim_dir + self.geo_feat_dim
            else:
                in_dim = hidden_dim_color
            
            if l == num_layers_color - 1:
                out_dim = 3 # 3 rgb
            else:
                out_dim = hidden_dim_color
            
            color_net.append(nn.Linear(in_dim, out_dim, bias=False))

        self.color_net = nn.ModuleList(color_net)

        # background network
        if self.bg_radius > 0:
            self.num_layers_bg = num_layers_bg        
            self.hidden_dim_bg = hidden_dim_bg
            self.encoder_bg, self.in_dim_bg = get_encoder(encoding_bg, input_dim=2, num_levels=4, log2_hashmap_size=19, desired_resolution=2048) # much smaller hashgrid 
            
            bg_net = []
            for l in range(num_layers_bg):
                if l == 0:
                    in_dim = self.in_dim_bg + self.in_dim_dir
                else:
                    in_dim = hidden_dim_bg
                
                if l == num_layers_bg - 1:
                    out_dim = 3 # 3 rgb
                else:
                    out_dim = hidden_dim_bg
                
                bg_net.append(nn.Linear(in_dim, out_dim, bias=False))

            self.bg_net = nn.ModuleList(bg_net)
        else:
            self.bg_net = None
        
        
        if not self.cuda_ray:
            # Add the final view_mlp, same as in sanerf-hq
            self.view_mlp = MLP(self.geo_feat_dim + self.in_dim_dir, 3, 32, 3, bias=False)

        self.freeze_nerf = freeze_nerf
        self.log_gradients = log_gradients
        
        #Freeze NeRF components if requested
        if self.freeze_nerf:
            self.freeze_nerf_components()


    def freeze_nerf_components(self):
        """Freeze all NeRF-related parameters """
        print("[INFO] Freezing NeRF components (encoder, sigma_net, color_net)")

        # Freeze main encoder (hashgrid)
        for param in self.encoder.parameters():
            param.requires_grad = False

        #Freeze sigma network
        for param in self.sigma_net.parameters():
            param.requires_grad = False
        
        #Freeze direction encoder
        for param in self.encoder_dir.parameters():
            param.requires_grad = False
        
        #Freeze color network
        for param in self.color_net.parameters():
            param.requires_grad = False
        
        # Freeze background network if exists
        if self.bg_radius > 0:
            for param in self.encoder_bg.parameters():
                param.requires_grad = False
            
            for param in self.bg_net.parameters():
                param.requires_grad = False
        
        print("[INFO] NeRF components frozen succesfully ")

    def unfreeze_nerf_components(self):
        """Unfreeze all NeRF-related parameters"""
        print("[INFO] Unfreezing NeRF components")

        
        for param in self.encoder.parameters():
            param.requires_grad = True

        
        for param in self.sigma_net.parameters():
            param.requires_grad = True
        
        
        for param in self.encoder_dir.parameters():
            param.requires_grad = True
        
        
        for param in self.color_net.parameters():
            param.requires_grad = True
        
        
        if self.bg_radius > 0:
            for param in self.encoder_bg.parameters():
                param.requires_grad = True
            
            for param in self.bg_net.parameters():
                param.requires_grad = True
        
        print("[INFO] NeRF components unfrozen successfully")


    def forward(self, x, d):
        # x: [N, 3], in [-bound, bound]
        # d: [N, 3], nomalized in [-1, 1]
        #print(f"NeRFNetwork: x={x.shape}, bound {self.bound}, dtype {x.dtype} ,min={x.min().item()}, max={x.max().item()}")

        if self.contract:
            density_outputs = self.density(x, proposal=-1)
            sigma = density_outputs['sigma']
            geo_feat = density_outputs['geo_feat']

            d_encoded = self.encoder_dir(d)
            color_feat = torch.cat([geo_feat, d_encoded], dim=-1)
            
            return{
                'sigma': sigma,
                'color': color_feat,
                'geo_feat': geo_feat
            }
        
        else:
            # sigma
            x = self.encoder(x, bound=self.bound)#, log_gradients=self.log_gradients)
            #print(f"NeRFNetwork: x={x.shape}, bound {self.bound}, dtype {x.dtype} ,min={x.min().item()}, max={x.max().item()}")
            
            h = x
            for l in range(self.num_layers):
                h = self.sigma_net[l](h)
                if l != self.num_layers - 1:
                    h = F.relu(h, inplace=True)

            #sigma = F.relu(h[..., 0])
            sigma = trunc_exp(h[..., 0])
            geo_feat = h[..., 1:]

            # color
            
            d = self.encoder_dir(d)
            h = torch.cat([d, geo_feat], dim=-1)
            for l in range(self.num_layers_color):
                h = self.color_net[l](h)
                if l != self.num_layers_color - 1:
                    h = F.relu(h, inplace=True)
            
            # sigmoid activation for rgb
            color = torch.sigmoid(h)

            return sigma, color


    def density(self, x, proposal=-1):
        # x: [N, 3], in [-bound, bound]
        #print(f"NeRFNetwork(density funcn): x={x.shape}, bound {self.bound}, dtype {x.dtype} ,min={x.min().item()}, max={x.max().item()}")
        
        if proposal >= 0 and self.contract and proposal < len(self.prop_encoders):
            x_encoded = self.prop_encoders[proposal](x, bound=self.bound)
            sigma_raw = self.prop_mlp[proposal](x_encoded)
            sigma = trunc_exp(sigma_raw.squeeze(-1))
            return {'sigma' : sigma}

        else:

            x_encoded = self.encoder(x, bound=self.bound)#, log_gradients=self.log_gradients)
            #print(f"NeRFNetwork(density funcn): x={x.shape}, bound {self.bound}, dtype {x.dtype} ,min={x.min().item()}, max={x.max().item()}")
            
            h = x_encoded
            for l in range(self.num_layers):
                h = self.sigma_net[l](h)
                if l != self.num_layers - 1:
                    h = F.relu(h, inplace=True)

            #sigma = F.relu(h[..., 0])
            sigma = trunc_exp(h[..., 0])
            geo_feat = h[..., 1:]
            #print(f"NeRFNetwork(density funcn): sigma={sigma.shape}, geo_feat={geo_feat.shape}, sigma_dtype {sigma.dtype}, geo_feat_dtype {geo_feat.dtype}")
            
        
            return {
                'sigma': sigma,
                'geo_feat': geo_feat,
            }

    def background(self, x, d):
        # x: [N, 2], in [-1, 1]

        h = self.encoder_bg(x) # [N, C]
        d = self.encoder_dir(d)

        h = torch.cat([d, h], dim=-1)
        for l in range(self.num_layers_bg):
            h = self.bg_net[l](h)
            if l != self.num_layers_bg - 1:
                h = F.relu(h, inplace=True)
        
        # sigmoid activation for rgb
        rgbs = torch.sigmoid(h)

        return rgbs

    # allow masked inference
    def color(self, x, d, mask=None, geo_feat=None, **kwargs):
        # x: [N, 3] in [-bound, bound]
        # mask: [N,], bool, indicates where we actually needs to compute rgb.

        if mask is not None:
            rgbs = torch.zeros(mask.shape[0], 3, dtype=x.dtype, device=x.device) # [N, 3]
            # in case of empty mask
            if not mask.any():
                return rgbs
            x = x[mask]
            d = d[mask]
            geo_feat = geo_feat[mask]

        d = self.encoder_dir(d)
        h = torch.cat([d, geo_feat], dim=-1)
        for l in range(self.num_layers_color):
            h = self.color_net[l](h)
            if l != self.num_layers_color - 1:
                h = F.relu(h, inplace=True)
        
        # sigmoid activation for rgb
        h = torch.sigmoid(h)

        if mask is not None:
            rgbs[mask] = h.to(rgbs.dtype) # fp16 --> fp32
        else:
            rgbs = h

        return rgbs        

    # optimizer utils
    def get_params(self, lr):

        params = [
            {'params': self.encoder.parameters(), 'lr': lr},
            {'params': self.sigma_net.parameters(), 'lr': lr},
            {'params': self.encoder_dir.parameters(), 'lr': lr},
            {'params': self.color_net.parameters(), 'lr': lr}, 
        ]
        if self.contract:
            params.extend([
                {'params': self.prop_encoders.parameters(), 'lr': lr},
                {'params': self.prop_mlp.parameters(), 'lr': lr},
                {'params': self.view_mlp.parameters(), 'lr': lr}
            ])

        if self.bg_radius > 0:
            params.append({'params': self.encoder_bg.parameters(), 'lr': lr})
            params.append({'params': self.bg_net.parameters(), 'lr': lr})
        
        return params
    
    def get_collision_stats(self):
        """Get hash collisions statitics for NeRF network"""
        collision_stats = {}

        #NeRF network collisions
        if hasattr(self.encoder, "get_collision_stats"):
            collision_stats["nerf_encoder"] = self.encoder.get_collision_stats()
        
        return collision_stats
