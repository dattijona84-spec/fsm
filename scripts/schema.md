|     |     |     |
| --- | --- | --- |
| **节点类型** | **属性名称** | **说明** |
| **Protocol（协议）** | name | 协议标准全称 |
|     | short_name | 协议简称 |
|     | version | 协议版本号 |
|     | layer | OSI 层级 |
|     | description | 协议功能概述 |
|     | base_protocol | 承载 / 底层协议 |
|     | default_port | 默认端口号 |
| **State（状态）** | name | 状态名称 |
|     | description | 状态功能描述 |
|     | is_initial | 是否为初始状态（布尔） |
|     | is_final | 是否为终止状态（布尔） |
|     | timeout | 最大停留时间（ms） |
|     | timeout_action | 超时后执行动作 |
| **Timer（计时器）** | name | 计时器名称 |
|     | duration | 持续时长 |
|     | type | 单次 / 周期类型 |
|     | reset_conditions | 重置条件列表 |
|     | start_condition | 启动条件 |
|     | expiration_behavior_type | 到期行为：异常终止 / 正常继续 |
| **Transition（转移）** | id  | 转移唯一标识 |
|     | name | 转移名称 |
|     | description | 转移描述 |
|     | priority | 优先级 |
|     | is_conditional | 是否条件转移 |
|     | invalid_triggers | 非法触发条件 |
|     | invalid_actions | 非法执行动作 |
|     | expected_error_handling | 错误处理预期 |
| **Message（报文）** | name | 报文名称 |
|     | message_type | 请求 / 响应 / 通知 / 错误 |
|     | direction | 传输方向 |
|     | min_length | 最小长度（字节） |
|     | max_length | 最大长度（字节） |
|     | is_mandatory | 是否强制支持 |
|     | is_retransmittable | 是否可重传 |
| **Parameter（字段）** | name | 字段名称 |
|     | offset | 偏移量（位 / 字节） |
|     | length | 字段长度 |
|     | data_type | 数据类型 |
|     | byte_order | 字节序 |
|     | value_range | 合法取值范围 |
|     | default_value | 默认值 |
|     | is_mandatory | 是否必填 |
|     | is_reserved | 是否保留字段 |
|     | description | 字段含义 |
|     | invalid_values | 非法取值 |
|     | boundary_values | 边界值 |
|     | malformed_values | 畸形 / 错误值 |
| **Constraint（约束）** | id  | 约束唯一标识 |
|     | name | 约束名称 |
|     | type | 时间 / 逻辑 / 数值 / 拓扑约束 |
|     | expression | 约束表达式 |
|     | severity | 严重程度 |
|     | failure_action | 违反后行为 |
|     | violation_scenarios | 违反场景 |
|     | expected_violation_response | 标准响应 |
| **Entity（实体）** | name | 通信实体名称 |
|     | type | 物理 / 逻辑 / 软件实体 |
|     | role | 发起 / 响应 / 中继角色 |
|     | description | 实体功能 |
|     | supported_protocols | 支持协议列表 |
| **Requirement（规范条文）** | id  | 条文编号 |
|     | text | 条文原文 |
|     | source | 文档来源 |
|     | page | 页码  |
|     | level | 强制级别：MUST/SHALL/SHOULD/MAY |

表 1：协议知识图谱节点及属性定义

| **关系名称** | **定义域** | **值域** | **说明** |
| --- | --- | --- | --- |
| **OUTGOING** | State | Transition | 状态→出边转移 |
| **TO_STATE** | Transition | State | 转移→目标状态 |
| **TRIGGERS** | Message | Transition | 报文触发转移 |
| **GENERATES_ACTION** | Transition | Message | 转移生成报文 |
| **GUARDS** | Constraint | Transition | 约束守卫转移 |
| **CONTAINS** | Message | Parameter | 报文包含字段 |
| **SENDS** | Entity | Message | 实体发送报文 |
| **RECEIVES** | Entity | Message | 实体接收报文 |
| **SPECIFIES** | Requirement | 任意节点 | 条文定义元素 |

表 2：核心逻辑关系

| **关系名称** | **定义域** | **值域** | **说明** |
| --- | --- | --- | --- |
| **INCLUDES** | Protocol | Protocol | 协议嵌套（如 DoIP over TCP） |
| **FOLLOWS** | Message | Message | 报文时序依赖 |
| **DEPENDS_ON** | Transition | Transition | 转移前置依赖 |
| **REFERENCES** | Parameter | Parameter | 字段关联约束 |
| **CONTAINS** | Parameter | Parameter | 字段嵌套（结构体 / 数组） |

表3：协议内部逻辑关系

|     |     |     |
| --- | --- | --- |
| **关系名称** | **转移** | **说明** |
| **STARTS_TIMER** | State → Timer | 进入状态时启动计时器 |
| **TRIGGERS_ON_EXPIRE** | Timer → Transition | 计时器到期触发状态转移 |
| **STOPS_TIMER** | Transition → Timer | 发生合法状态转移时，中止计时器倒计时 |
| **RESETS_TIMER** | Message → Timer | 收到特定心跳 / 维持报文时，直接重置计时器 |

表4：计时器生命周期关系