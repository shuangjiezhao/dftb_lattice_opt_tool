# -*- coding: utf-8 -*-
"""
Created on Tue Jun 20 11:27:34 2023

@author: image
"""

import os
import re
import shutil
import warnings

import ase
import numpy as np
from ase import io


class lattice_opt:
    def __init__(self):
        self.gradient_number = None
        self.step_length = None
        self.folder_name = None
        self.folder_path = None
        self.output = None
        self.subdir_layernum = None
    
    def save_parameters(self,gradient_number,step_length,folder_name,folder_path,output,subdir_layernum):
        self.gradient_number = gradient_number
        self.step_length = step_length
        self.folder_name = folder_name
        self.folder_path = folder_path
        self.output = output
        self.subdir_layernum = subdir_layernum

#pre-set DFTB angular momenta
#the right values depend on the Slater-Koster set, check them against its README
    def pre_set_momenta(self):
        angular_m_dic = {
            'C': 'C = "p"',
            'H': 'H = "s"',
            'O': 'O = "p"',
            'N': 'N = "p"',
            'Si': 'Si = "p"',
            'S': 'S = "p"',
            'B': 'B = "p"',
            'P': 'P = "d"',
            'F': 'F = "p"'
        }
        return angular_m_dic
    
    #add more if you want
    def add_momenta(self,angular_m_dic,symbol,shell):
        angular_m_dic[symbol] = f'{symbol} = "{shell}"'
        return angular_m_dic
    
    #delete what you want
    def delete_momenta(self,angular_m_dic,symbol):
        angular_m_dic.pop(symbol,None)
        return angular_m_dic
    
#read path of geometry files
    def read_path(self,pwd):
        #the list is sorted, so layer_sep_index can be written in the same order on every computer
        result_dir = os.path.abspath(f'{self.folder_path}/{self.folder_name}')
        geo_path_list = []
        for root,dirs,files in os.walk(pwd):
            #folders made by an earlier run are not input
            dirs[:] = sorted(d for d in dirs if os.path.abspath(os.path.join(root,d)) != result_dir)
            if self.output not in files:
                continue
            if dirs:
                warnings.warn(f'{os.path.join(root,self.output)} is skipped because its folder has subfolders')
            else:
                geo_path_list.append(os.path.join(root,self.output))
        return geo_path_list

#read and get geometry ready based on lattice gradient
    def lattice_sep(self,geo,scale_atoms=True): #geo is ase Atoms
        #scale_atoms=True strains the atoms together with a and b
        #scale_atoms=False keeps the Cartesian positions, so all strain sits at the cell border
        n = self.gradient_number
        step_len = self.step_length
        vector = geo.get_cell()
        if not vector[0:2].any(axis=1).all():
            raise ValueError('the structure has no lattice vectors a and b to change')
        if 1-n*step_len <= 0:
            raise ValueError('gradient_number*step_length must be smaller than 1')
        geo_collect = []
        for i in range(-n,n+1,1):
            geo_copy = geo.copy()
            vector_opt = list([j*(1+i*step_len) for j in vector[0:2]])
            vector_opt.append(vector[2])
            print(vector_opt)
            geo_copy.set_cell(vector_opt,scale_atoms=scale_atoms)
            geo_collect.append(geo_copy)
        return geo_collect

#names of the gradient folders, from the smallest to the largest lattice
    def _step_names(self):
        n = self.gradient_number
        return [str(j*self.step_length) for j in range(-n,n+1,1)]

#folder that holds all gradients of one original geometry
    def _structure_dir(self,geo_path):
        segment = re.split('/|\\\\',geo_path)[0:-1]
        #'..' would lead out of folder_name
        segment = [s for s in segment[-self.subdir_layernum-1::] if s not in ('','.','..')]
        return '/'.join([f'{self.folder_path}/{self.folder_name}']+segment)

    def _check_same_length(self,**lists):
        if len({len(i) for i in lists.values()}) > 1:
            sizes = ', '.join(f'{name} has {len(i)}' for name,i in lists.items())
            raise ValueError(f'one entry per structure is needed, but {sizes}')

#create different folders based on gradient and name of first folder
    def folders_make(self,geo_path_list):
        #check everything first, so that nothing is half created
        used = {}
        for i in geo_path_list:
            path = self._structure_dir(i)
            if path in used:
                raise FileExistsError(f'{used[path]} and {i} would both use {path}, increase subdir_layernum')
            used[path] = i
            for name in self._step_names():
                if os.path.exists(os.path.join(path,name)):
                    raise FileExistsError(f'{os.path.join(path,name)} already exists')
        for path in used:
            for name in self._step_names():
                os.makedirs(os.path.join(path,name))
        return
                
#assign geometry into correct folders
    def assign_geo(self,geo_collect_all,geo_path_list):
        #give geometry collection of every original geometry, how many gradients, and the whole list of path of original geometry
        self._check_same_length(geo_collect_all=geo_collect_all,geo_path_list=geo_path_list)
        for i,j in zip(geo_collect_all,geo_path_list):
            for name,m in zip(self._step_names(),i):
                io.write(f'{self._structure_dir(j)}/{name}/dftb_in.gen',m)
        return       

#read the template without its 'Geometry = GenFormat {' line, which assign_hsd writes
    def _read_template(self,path_hsd_template):
        with open(path_hsd_template,encoding='utf-8') as template:
            lines = [line.rstrip() for line in template if line.strip()]
        start = self._find_line(lines,r'Geometry\b')
        if start is None:
            #templates may leave the Geometry line out and begin with the <<< line
            start = self._find_line(lines,'<<<')
            if start is None:
                raise ValueError(f'{path_hsd_template} has no Geometry block')
        else:
            if not re.match(r'\s*Geometry\s*=?\s*GenFormat\s*\{\s*(#.*)?$',lines[start],re.I):
                raise ValueError(f'the Geometry block of {path_hsd_template} must begin with "Geometry = GenFormat {{"')
            if any(not line.lstrip().startswith('#') for line in lines[:start]):
                raise ValueError(f'the Geometry block must come first in {path_hsd_template}')
            start += 1
        lines = lines[start:]
        if not any(re.match(r'\s*<<<.*dftb_in\.gen',line) for line in lines):
            warnings.warn(f'{path_hsd_template} does not read dftb_in.gen, the file with the changed lattice')
        return lines

    def _find_line(self,lines,pattern):
        for i,line in enumerate(lines):
            if re.match(r'\s*'+pattern,line,re.I):
                return i
        return None

#put new lines at the top of the block that begins with pattern, replacing old settings of the same name
    def _fill_block(self,lines,pattern,new_lines,name):
        start = self._find_line(lines,pattern+r'\s*\{\s*(\}\s*)?(#.*)?$')
        if start is None:
            raise ValueError(f'the hsd template needs a {name} block that ends its first line with {{')
        indent = re.match(r'\s*',lines[start]).group()
        head = lines[start].split('#')[0].rstrip()
        if head.endswith('}'):
            lines = lines[:start]+[head[:-1].rstrip(),indent+'}']+lines[start+1:]
        keys = {line.split('=')[0].strip().lower() for line in new_lines}
        depth = 1
        rest = []
        for i,line in enumerate(lines[start+1:],start+1):
            if depth == 1 and '=' in line and line.split('=')[0].strip().lower() in keys:
                continue
            code = line.split('#')[0]
            depth += code.count('{')-code.count('}')
            rest.append(line)
            if depth <= 0:
                rest += lines[i+1:]
                break
        return lines[:start+1]+[f'{indent}  {line}' for line in new_lines]+rest

#generate hsd for every original geometry
    def generate_hsd(self,geo_list,path_hsd_template,angular_m_dic,layer_sep_index):
#geo_list holds the original geometries, or their collections from lattice_sep
#layer_sep_index is a list in the same order as geo_list: the number of the last atom that may move,
#counted from 1 as in DFTB+, or None to move all atoms
        self._check_same_length(geo_list=geo_list,layer_sep_index=layer_sep_index)
        template = self._read_template(path_hsd_template)
        hsd_collect = []
        for geo,sep in zip(geo_list,layer_sep_index):
            if not isinstance(geo,ase.Atoms):
                geo = geo[0]
            species = list(dict.fromkeys(geo.get_chemical_symbols()))
            missing = [symbol for symbol in species if symbol not in angular_m_dic]
            if missing:
                raise KeyError(f'no angular momentum for {", ".join(missing)}, add it with add_momenta')
            if sep is None:
                sep = -1
            elif isinstance(sep,(int,np.integer)) and not 1 <= abs(sep) <= len(geo):
                raise ValueError(f'layer_sep_index {sep} does not fit a structure with {len(geo)} atoms')
            
            hsd_content = self._fill_block(template,r'MaxAngularMomentum\s*=?',
                                           [angular_m_dic[symbol] for symbol in species],'MaxAngularMomentum')
            hsd_content = self._fill_block(hsd_content,r'Driver\s*=\s*\w+',
                                           [f'MovedAtoms = 1:{sep}'],'Driver')
            hsd_collect.append(np.array(hsd_content,dtype=object))
            
        return hsd_collect

#assign dftb_in.hsd into correct folders
    def assign_hsd(self,geo_collect_all,hsd_collect,geo_path_list):
        self._check_same_length(geo_collect_all=geo_collect_all,hsd_collect=hsd_collect,geo_path_list=geo_path_list)
        for i,j,k in zip(geo_collect_all,geo_path_list,hsd_collect):
            for name,m in zip(self._step_names(),i):
                with open(f'{self._structure_dir(j)}/{name}/dftb_in.hsd','w',encoding='utf-8') as hsd_file:
                    hsd_file.write('Geometry = GenFormat {'+'\n')
                    for line in k:
                        hsd_file.write(str(line)+'\n')
        return
    
#assign submit file into correct folders
    def assign_submit(self,geo_collect_all,path_submit_template,geo_path_list):
        self._check_same_length(geo_collect_all=geo_collect_all,geo_path_list=geo_path_list)
        for i,j in zip(geo_collect_all,geo_path_list):
            for name,m in zip(self._step_names(),i):
                shutil.copy2(path_submit_template,f'{self._structure_dir(j)}/{name}')
        return
