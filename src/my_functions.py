#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import yaml

class objcfg :
    def __init__(self,entries) :
        self.__dict__.update(**entries)

def get_checked_cfg(fname) :

    with open(fname,"r") as cfgfile :
        cfg = yaml.load(cfgfile, Loader=yaml.SafeLoader)
        for inc in cfg.get('include',[]) :
            cfg.update(yaml.load(open(inc)))

            #print cfg
        return objcfg(cfg)
    
