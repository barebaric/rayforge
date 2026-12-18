# 固件兼容性

此页面记录与 Rayforge 一起使用的激光控制器的固件兼容性。

## 概述

Rayforge 主要为**基于 GRBL 的控制器**设计，但也支持 Marlin、Smoothieware 和其他固件类型。

### 兼容性矩阵

| 固件             | 版本  | 状态     | 驱动程序                                 | 备注                    |
| ---------------- | ----- | -------- | ---------------------------------------- | ----------------------- |
| **GRBL**         | 1.1+  | 完全支持 | GRBL (USB/Serial) (+ compatibility mode) | 推荐                    |
| **GRBL**         | 1.1+  | 实验性   | GRBL (Bluetooth)                         | 已配对的蓝牙 SPP 设备   |
| **grblHAL**      | 2023+ | 兼容     | GRBL (USB/Serial) / grblHAL (Telnet)     | 现代 GRBL 分支          |
| **GRBL**         | 0.9   | 有限     | GRBL (USB/Serial)                        | 较旧，可能有问题        |
| **FluidNC**      | 全部  | 兼容     | FluidNC / ESP3D (Web API)                | 基于 ESP32              |
| **Smoothieware** | 全部  | 兼容     | SmoothieDriver (Telnet)                  | 基于网络                |
| **Marlin**       | 2.0+  | 兼容     | Marlin 串口                              | 需要激光模式            |
| **ESP3D**        | 全部  | 兼容     | grblHAL (Telnet) / Web API               | v2: Telnet, v3: Web API |
| **OctoPrint**    | 全部  | 兼容     | OctoPrint                                | 见下方说明              |
| **ForgeFIRM**    | 全部  | 实验性   | ForgeFIRM（任务上传）                    | Glowforge；HTTPS API    |
| **Epilog**       | 全部  | 兼容     | Epilog Zing / Epilog Helix               | 以太网打印队列          |
| **其他**         | -     | 不支持   | -                                        | 请求支持                |

---

## GRBL 固件

**状态：** 完全支持 **版本：** 1.1+ **驱动程序：** GRBL (USB/Serial) (+ compatibility mode)

### GRBL 1.1（推荐）

**什么是 GRBL 1.1？**

GRBL 1.1 是业余 CNC 和激光机器最常见的固件。2017 年发布，它稳定、文档齐全且广泛支持。

**Rayforge 支持的功能：**

- 串口通信（USB）
- 实时状态报告
- 激光模式（M4 恒定功率）
- 设置读/写（$$、$X=value）
- 归零循环（$H）
- 工作坐标系（G54）
- 点动命令（$J=）
- 进给率覆盖
- 软限位
- 硬限位（终点开关）

**已知限制：**

- 功率范围：0-1000（S 参数）
- 无网络连接（仅 USB）
- 板载内存有限（小 G 代码缓冲区）

### 检查 GRBL 版本

**查询版本：**

连接到控制器并发送：

```
$I
```

**响应示例：**

```
[VER:1.1h.20190825:]
[OPT:V,15,128]
```

- `1.1h` = GRBL 版本 1.1h
- 日期表示构建

### GRBL 0.9（较旧）

**状态：** 有限支持

GRBL 0.9 是较旧的版本，有一些兼容性问题：

**差异：**

- 状态报告格式不同
- 无激光模式（M4） - 仅使用 M3
- 设置较少
- 点动语法不同

**如果您有 GRBL 0.9：**

1. **升级到 GRBL 1.1**（如果可能）（推荐）
2. **使用 M3 而不是 M4**（功率不太可预测）
3. **彻底测试** - 某些功能可能无法工作

**升级说明：** 参见 [GRBL Wiki](https://github.com/gnea/grbl/wiki)

### GRBL (USB/Serial — compatibility mode) 驱动程序

Rayforge 包含第二个串行 GRBL 驱动程序，适用于标准缓冲计数驱动程序导致误报或通信错误的设备。

**工作原理：**

- 使用乒乓协议：发送一行，等待 "ok"，发送下一行
- 无需字符计数缓冲管理
- 无死锁检测或 stall 恢复
- 在某些设备上更简单、更可预测

**何时使用：**

- 你的设备在使用标准驱动程序时出现缓冲 stall 误报
- 使用标准驱动程序时间歇性出现通信错误
- 你的设备具有异常的缓冲行为

**何时不使用：**

- 标准 GRBL (USB/Serial) 驱动程序在大多数设备上可靠工作
- Simple 驱动程序缺乏死锁恢复，因此作业可能在丢失 "ok" 响应时停止而无法自动恢复

---

## GRBL (Bluetooth) 驱动程序

**状态：** 实验性 **固件：** GRBL **驱动程序：** GRBL (Bluetooth)

GRBL
(Bluetooth) 驱动程序通过蓝牙经典串口协议 (SPP/RFCOMM) 连接控制器，许多基于 ESP32 的激光控制器都提供该协议。连接由操作系统直接建立，因此不需要
`/dev/rfcomm*` 桥接或传出 COM 端口。

**使用 GRBL (Bluetooth) 驱动程序：**

1. **在操作系统的蓝牙设置中配对控制器**
2. **在机器设置中选择“GRBL (Bluetooth)”**
3. **从列表中选择设备**，或手动输入其地址
4. **保持默认的 RFCOMM 信道 1**，除非设备使用其他信道

支持 Linux、macOS 和 Windows。不支持低功耗蓝牙 (BLE)。

## grblHAL

**状态：** 兼容 **版本：** 2023+ **驱动程序：** GRBL (USB/Serial)、grblHAL (Telnet)

### 什么是 grblHAL？

grblHAL 是 GRBL 的现代分支，具有增强功能：

- 多控制器硬件支持（STM32、ESP32 等）
- 以太网/WiFi 网络
- SD 卡支持
- 更多 I/O 引脚
- 增强的激光支持

**与 Rayforge 的兼容性：**

- **完全兼容** - grblHAL 维护 GRBL 1.1 协议
- 所有 GRBL 功能都工作
- 网络功能通过 grblHAL (Telnet) 驱动支持
- 状态报告与 GRBL 相同

**使用 grblHAL：**

1. 在 Rayforge 中选择"GRBL (USB/Serial)"驱动程序
2. 通过 USB 串口连接（就像 GRBL）
3. 所有功能按 GRBL 记录工作

如需通过网络而非 USB 连接，请使用下文介绍的 grblHAL (Telnet) 驱动。

---

## grblHAL (Telnet) 驱动

**状态：** 支持 **固件：** grblHAL、ESP3D 和其他网络化 GRBL 控制器 **驱动程序：** grblHAL (Telnet)

### 关于 grblHAL (Telnet) 驱动

grblHAL
(Telnet) 驱动通过网络 Telnet 接口连接基于 GRBL 的控制器。适用于内置 WiFi 或以太网的板子——无需 USB 电缆。

启用 LWIP mDNS 的 grblHAL 构建会广播 `_telnet._tcp`，因此向导能立即找到它们，并在列出之前用 `$I`
构建信息命令确认每块板子。固件不会通过 mDNS 广播的板子由窄范围子网扫描（仅 telnet 端口、有限并发和每主机超时）发现，并进行同样的确认。

**功能：**

- 网络连接（以太网/WiFi）
- 兼容基于 grblHAL 和 ESP3D 的板子
- 与串口驱动相同的 GRBL 协议

**使用 grblHAL (Telnet) 驱动：**

1. **在控制器上配置网络**（WiFi 或以太网）
2. 在机器设置中**选择"grblHAL (Telnet)"**驱动
3. **输入主机名或 IP 地址**以及控制器的端口
4. **连接** — 驱动通过 Telnet 通信

**要求：**

- 网络化 GRBL 兼容控制器（grblHAL、ESP3D 等）
- 控制器和计算机在同一网络
- 控制器上启用了 Telnet 接口

---

## FluidNC / ESP3D (Web API) 驱动

**状态：** 支持 **固件：** FluidNC、ESP3D v3 **驱动程序：** FluidNC / ESP3D (Web API)

### 关于 Web API 驱动

FluidNC / ESP3D (Web API) 驱动使用控制器的 HTTP/WebSocket 接口——与其 Web
UI 使用的接口相同。与 telnet 驱动相比，它增加了文件上传以及设备设置的读写，并且 Rayforge 会通过 mDNS 自动发现 FluidNC 和 ESP3D
v3 设备。

**使用 Web API 驱动：**

1. 在控制器上**配置网络**（WiFi 或以太网）
2. 在机器设置中**选择"FluidNC / ESP3D (Web API)"**驱动
3. **输入主机名或 IP 地址**以及 HTTP/WebSocket 端口（FluidNC 两者通常都是 80）
4. **连接**

**要求：**

- FluidNC 或 ESP3D v3 固件
- 控制器与计算机在同一网络

---

## Smoothieware

**驱动程序：** GRBL (USB/Serial)（兼容模式）

### 兼容性说明

Smoothieware 使用不同的 G 代码语法：

**主要差异：**

| 功能         | GRBL          | Smoothieware    |
| ------------ | ------------- | --------------- |
| **激光开**   | `M4 S<value>` | `M3 S<value>`   |
| **功率范围** | 0-1000        | 0.0-1.0（浮点） |
| **状态**     | `<...>` 格式  | 不同格式        |

**在 Rayforge 中使用 Smoothieware：**

1. 在机器设置 > G 代码 > 方言中**选择 Smoothieware 方言**
2. **首先用低功率**测试
3. **验证功率范围**与您的配置匹配
4. **无实时状态** - 反馈有限

**限制：**

- 状态报告不完全兼容
- 功率缩放可能不同
- 不支持设置（$$ 命令）
- 在真实硬件上未测试

**建议：** 如果可能，改用 GRBL 兼容固件。

---

## Marlin

**版本：** 2.0+ 带激光支持 **驱动程序：** Marlin 串口

### Marlin 串口驱动程序

Rayforge 包含一个专用的 MarlinSerialDriver，通过串口 (USB) 连接到 Marlin 固件。Marlin
2.0+ 在正确配置时可以控制激光。

**功能：**

- 串口通信 (USB)
- Marlin 握手协议（等待 "start" 消息）
- 逐行 G 代码流式传输，带 `ok` 确认
- M114 位置轮询
- 作业执行，带细粒度进度报告
- 归零 (G28)、点动、移动、换刀 (T)
- WCS 偏移设置 (G10 L2 P)
- 通过 Marlin G 代码方言控制激光功率
- 通过 M410 (Quick Stop) 取消
- 自动配置探测（查询 M115、M211、M503）

**要求：**

1. **Marlin 2.0 或更高版本**固件
2. **已启用激光功能：**
   ```cpp
   #define LASER_FEATURE
   #define LASER_POWER_INLINE
   ```
3. **配置正确的功率范围：**
   ```cpp
   #define SPEED_POWER_MAX 1000
   ```

**在 Rayforge 中使用 Marlin：**

1. 在机器设置中**选择 "Marlin (Serial)" 驱动程序**
2. **设置串行端口**和波特率（通常为 115200）
3. 在机器设置 > G 代码 > 方言中**选择 Marlin 方言**
4. **为激光使用配置 Marlin**
5. **测试功率范围**（0-1000 或 0-255）

**限制：**

- 不支持读取/写入设置（如 GRBL 的 `$$`）
- 无网络连接（仅 USB）

---

## 固件升级指南

### 升级到 GRBL 1.1

**为什么要升级？**

- 激光模式（M4）用于恒定功率
- 更好的状态报告
- 更可靠
- 更好的 Rayforge 支持

**如何升级：**

1. **识别您的控制器板：**
   - Arduino Nano/Uno（ATmega328P）
   - Arduino Mega（ATmega2560）
   - 自定义板

2. **下载 GRBL 1.1：**
   - [GRBL Releases](https://github.com/gnea/grbl/releases)
   - 获取最新的 1.1 版本（推荐 1.1h）

3. **刷入固件：**

   **使用 Arduino IDE：**

   ```
   1. 安装 Arduino IDE
   2. 打开 GRBL 草图（grbl.ino）
   3. 选择正确的板和端口
   4. 上传
   ```

   **使用 avrdude：**

   ```bash
   avrdude -c arduino -p m328p -P /dev/ttyUSB0 \
           -U flash:w:grbl.hex:i
   ```

4. **配置 GRBL：**
   - 通过串口连接
   - 发送 `$$` 查看设置
   - 为您的机器配置

### 升级前备份

**保存您的设置：**

1. 连接到控制器
2. 发送 `$$` 命令
3. 复制所有设置输出
4. 保存到文件

**升级后：**

- 逐个恢复设置：`$0=10`、`$1=25` 等。
- 或使用默认值并重新配置

---

## 控制器硬件

### 常见控制器

| 板                      | 典型固件 | Rayforge 支持 |
| ----------------------- | -------- | ------------- |
| **Arduino CNC Shield**  | GRBL 1.1 | 优秀          |
| **MKS DLC32**           | grblHAL  | 优秀          |
| **Ruida**               | 专有     | 实验性        |
| **Epilog Zing / Helix** | 专有     | 稳定          |
| **OctoPrint (Pi)**      | 多种     | 良好          |

### 推荐控制器

为了最佳的 Rayforge 兼容性：

1. **Arduino Nano + CNC Shield**（GRBL 1.1）
   - 便宜（约 $10-20）
   - 易于刷入
   - 文档齐全

2. **MKS DLC32**（grblHAL）
   - 现代（基于 ESP32）
   - WiFi 功能
   - 活跃开发

3. **自定义 GRBL 板**
   - 市场上有很多可用
   - 检查 GRBL 1.1+ 支持

---

## 固件配置

### 激光的 GRBL 设置

**基本设置：**

```
$30=1000    ; 最大主轴/激光功率（1000 = 100%）
$31=0       ; 最小主轴/激光功率
$32=1       ; 激光模式启用（1 = 开）
```

**机器设置：**

```
$100=80     ; X 步/mm（为您的机器校准）
$101=80     ; Y 步/mm
$110=3000   ; X 最大速率（mm/min）
$111=3000   ; Y 最大速率
$120=100    ; X 加速度（mm/sec）
$121=100    ; Y 加速度
$130=300    ; X 最大行程（mm）
$131=200    ; Y 最大行程（mm）
```

**安全设置：**

```
$20=1       ; 软限位启用
$21=1       ; 硬限位启用（如果您有终点开关）
$22=1       ; 归零启用
```

### 测试固件

**基本测试序列：**

1. **连接测试：**

   ```
   发送: ?
   期望: <Idle|...>
   ```

2. **版本检查：**

   ```
   发送: $I
   期望: [VER:1.1...]
   ```

3. **设置检查：**

   ```
   发送: $$
   期望: $0=..., $1=..., 等。
   ```

4. **移动测试：**

   ```
   发送: G91 G0 X10
   期望: 机器在 X 方向移动 10mm
   ```

5. **激光测试（极低功率）：**
   ```
   发送: M4 S10
   期望: 激光开启（暗）
   发送: M5
   期望: 激光关闭
   ```

---

## 固件问题故障排除

### 固件无响应

**症状：**

- 命令无响应
- 连接失败
- 不报告状态

**诊断：**

1. **检查波特率：**
   - GRBL 1.1 默认：115200
   - GRBL 0.9：9600
   - 两者都尝试

2. **检查 USB 电缆：**
   - 数据电缆，不是仅充电
   - 用已知好的电缆更换

3. **检查端口：**
   - Linux：`/dev/ttyUSB0` 或 `/dev/ttyACM0`
   - Windows：COM3、COM4 等。
   - 在 Rayforge 中选择了正确的端口

4. **用终端测试：**
   - 使用 screen、minicom 或 PuTTY
   - 发送 `?` 看是否得到响应

### 固件崩溃

**症状：**

- 控制器在作业期间锁定
- 随机断开连接
- 行为不一致

**可能原因：**

1. **缓冲区溢出** - G 代码文件太复杂
2. **电气噪声** - 接地不良或 EMI
3. **固件错误** - 升级到最新版本
4. **硬件问题** - 控制器故障

**解决方案：**

- 升级固件到最新稳定版本
- 简化 G 代码（降低精度，更少段）
- 在 USB 电缆上添加铁氧体磁珠
- 改善接地和电缆布线

### 固件错误

**症状：**

- 命令被拒绝
- 意外行为
- 错误消息

**解决方案：**

1. 查询固件版本：`$I`
2. 与 Rayforge 期望比较
3. 升级或选择正确的方言

---

## Ruida 控制器

Rayforge 通过 **Ruida RPA** 驱动程序连接基于 Ruida 的控制器（例如 RDC6442、RDC6445、Ruida
R5），该驱动程序通过 USB 或 UDP 使用控制器原生协议通信，或经由 Ruida Protocol Analyzer 通过 TUI
RPC 连接。Generic Ruida RPA 和 Monport MP-570 60W CO2 设备配置文件为新机器提供起点。

**功能：**

- USB 和 UDP 连接；两者都配置时，Rayforge 会在插拔线缆时自动在两者之间切换
- 发送作业，支持位置报告、点动、回零和移动到位置
- 边框定位以关束绝对移动描画作业轮廓，因此无需触发激光即可工作
- 遵循每个步骤的 Power Mode 设置：Dynamic 启用控制器的功率缩放，Constant 将其禁用
- 串口可从带 VID:PID 匹配的 USB 设备下拉列表中绑定，因此操作系统重新枚举 USB 设备后自动重连仍能跟随机器

**功率调节设置：**

- **Power scaling** — 在工作流的切割速度降低时提高发出的最小功率
- **VECTOR power floor** — 加速和减速期间矢量切割补偿的最小功率，减少线段端部的过烧
- **IMAGE power bias** — 加到光栅扫描线上的功率，因为 CO2 激光管在极低功率下不点火

**限制：**

- 实验性 — 目前已在 RDC6442S 控制器（Monport MP570 CO2）上测试
- 不生成 G 代码；Ruida 使用自己的专有协议
- 尚不支持旋转模式

---

## Epilog 激光机

带以太网打印队列的 Epilog 激光机（Zing 16、Zing 24/6030、Helix 18 和 Helix 24）通过
**Epilog Zing** 或 **Epilog Helix** 驱动连接。任务会编码为 Epilog 打印任务，并通过 LPD 协议上传到
机器的打印队列；请在激光机的控制面板上启动。Rayforge 无法在这些机器上执行回零、点动、查询状态或
移动激光头，对焦和辅助气需在激光机上设置。

框定会上传一个光束关闭的轮廓任务。驱动选项包括机器地址和打印端口、可选的打印队列名称、任务前缀、
硬件自动对焦、光栅分辨率（Zing 100–1000 DPI，Helix 75–1200 DPI）以及矢量频率。详情请参阅
[常规设置](../machine/general.md#epilog)。

---

## OctoPrint

Rayforge 包含一个 OctoPrint 驱动程序，可通过网络直接向 OctoPrint 服务器提交 G 代码。如果您的激光器连接到运行 OctoPrint 的 Raspberry
Pi 或其他计算机上，这将非常有用。

**功能：**

- WebSocket 连接用于实时状态更新
- 当 WebSocket 不可用时回退到 REST 轮询
- 连接丢失时自动重连
- 提交作业并自动开始打印
- 点动、回零和暂停/恢复控制
- OctoPrint 应用密钥的"请求访问"流程

**使用 OctoPrint 驱动程序：**

1. 在机器设置中选择"OctoPrint"驱动程序
2. 输入您的 OctoPrint 服务器的主机名或 IP 地址
3. 设置端口（默认：80）
4. 点击"请求访问"通过 OctoPrint 的应用密钥系统获取 API 密钥
5. 连接 — Rayforge 将建立 WebSocket 连接

**限制：**

- 无法通过 OctoPrint 读取或写入固件设置
- OctoPrint 不报告探针结果
- 不支持读取 WCS 偏移

---

## ForgeFIRM（Glowforge）

[ForgeFIRM](https://docs.forgefirm.org/) 是 Glowforge 激光机的开源固件。**ForgeFIRM（任务上传）**
驱动通过 HTTPS 将每个任务完整上传到机器的任务执行器，而不是逐行发送 G 代码，因此网络缓慢不会中断切割。
控制器每确认一行，进度就会更新。

**使用 ForgeFIRM 驱动：**

1. 在机器控制面板的 **System → API tokens** 中创建 API 令牌，勾选读取、事件、运行任务和点动
2. 从 **Glowforge (ForgeFIRM)** 配置文件添加机器，或在机器设置中选择“ForgeFIRM（任务上传）”驱动
3. 输入机器的主机名或 IP 地址以及令牌
4. 可选：输入面板 Setup 卡片上的证书指纹。留空时会在首次连接时从机器读取并记住
5. 用机器上的按钮启动每个任务

**限制：**

- 回原点、清除报警以及暂停或继续需在机器上完成（控制面板和按钮）；API 不提供这些功能
- 程序大小限制为 16 MiB；不接受 `$` 命令，控制台中也不接受
- 无法读取或写入固件设置

---

### 其他请求的功能

用户已请求支持：

- **Trocen/AWC** - 商业激光控制器
- **ESP32 WiFi** - grblHAL 的网络连接
- **激光 API** - 直接机器 API（无 G 代码）

**状态：** 目前不支持。欢迎在 GitHub 上提交功能请求。

## 贡献

要添加固件支持：

1. 在 `rayforge/machine/driver/` 中实现驱动程序
2. 在 `rayforge/machine/models/dialect.py` 中定义 G 代码方言
3. 在真实硬件上彻底测试
4. 提交带有文档的拉取请求

---

## 相关页面

- [G 代码方言](gcode-dialects) - 方言详情
- [设备设置](../machine/device.md) - GRBL 配置
- [连接问题](../troubleshooting/connection.md) - 连接故障排除
- [常规设置](../machine/general.md) - 机器设置
