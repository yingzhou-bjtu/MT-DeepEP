# DeepEP

[ProbeEP 接入说明](integrations/probeep/README.md)：在 MUSA 上按当前层路由为 SGLang prefill 分流热点专家。默认 DeepEP 路径不变。

## 依赖
### 硬件：
- 8卡 S5000 服务器
### 软件需要 musa sdk 5.3.0 及之后的软件栈
- ddk: musa_5.3.0-server_amd64.deb
- mt_peermem: mt-peermem_1.5_amd64.deb
- musa_toolkits: musa_toolkits_5.3.0.tar.gz
- mccl: mccl.2.5.0.PH1.tar.gz
- mudnn: mudnn.3.5.0.PH1.tar.gz
- mtshmem: mtshmem.PH1.tar.gz
- mtml: mtml_2.5.0_amd64.deb
- torch_musa: v2.9.1

## host驱动配置
```shell
# 安装驱动
sudo dpkg -i musa_5.3.0-server_amd64.deb

# 添加驱动加载参数
sudo vim /etc/modprobe.d/mtgpu.conf
# 最后一行添加 options mtgpu tp_pci_ob_enable=1 tp_pci_vender_id=0x15B3

# 更新开机加载参数并重启服务器。
## ubuntu 系统：
sudo update-initramfs -u -k $(uname -r)
## Alinux 系统：
sudo dracut --kver $(uname -r) -f
# 然后重启服务器，下次进入系统时生效。

# 确认加载参数加载成功
cat /sys/module/mtgpu/parameters/tp_pci_vender_id
# 输出结果为 5555 即加载成功

# 安装mt-peermem并加载
sudo dpkg -i mt-peermem_1.5_amd64.deb
sudo modprobe -v mt_peermem
```

## 容器环境
容器环境里面安装 musa sdk 软件栈
```shell
# 解压软件包
tar zxf musa_toolkits*.tar.gz
tar zxf mccl*.tar.gz
tar zxf mudnn*.tar.gz
tar zxf mtshmem*.tar.gz
tar zxf torch_musa*.tar.gz

# 安装软件包
cd ./ && dpkg -i *mtml_*.deb && cd -
cd ./musa_toolkits_install && ./install.sh && cd -
cd ./mccl && ./install.sh && cd -
cd ./mudnn && ./install_mudnn.sh && cd -
cd ./mtshmem && bash install.sh && cd -
cd ./ && pip install --force-reinstall --no-deps torch-*-cp310-cp310-linux_x86_64.whl && cd -
cd ./ && pip install --force-reinstall --no-deps torch_musa-*-cp310-cp310-linux_x86_64.whl && cd -
```

## 编译安装
```shell
# 编译
bash ./install.sh
# 安装
pip install --force-reinstall dist/*.whl
```

## 运行前环境变量
以下环境变量在不同参数下有不同的性能表现，可根据实际情况做调整。
```shell
# 某些驱动版本要求设置页表大小
export MUSA_DEVICE_PAGE_SIZE=0x1000
```

```shell
# 使用 cpu nic
export NVSHMEM_IBGDA_NIC_HANDLER=cpu
# 或者使用 gpu nic
export NVSHMEM_IBGDA_NIC_HANDLER=gpu
```

```shell
# 使用 hostmem
export NVSHMEM_IBGDA_FORCE_NIC_BUF_MEMTYPE=hostmem
# 或者使用 gpumem
export NVSHMEM_IBGDA_FORCE_NIC_BUF_MEMTYPE=gpumem
```

## 使用
使用方式完全对齐官方，用例参考[测试用例](tests)，安装完deepep后可以使用测试用例进行测试，看是否正常运行
```shell
# 单节点测试
python tests/test_intranode.py
# 单节点低延迟, mtlink 测试
python tests/test_low_latency.py
# 单节点低延迟, rdma 测试
python tests/test_low_latency.py --disable-nvlink
```

## FAQ
- 若使用 musa sdk 5.3.0 之前的软件站，由于编译器rdc编译使用方式不同，以及对mtx和部分built in支持不全，此版本会出现编译问题。
- 若要使用NVSHMEM_IBGDA_NIC_HANDLER=cpu，还需要安装mtgdrcpy
