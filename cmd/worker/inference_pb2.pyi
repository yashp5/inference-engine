from google.protobuf.internal import containers as _containers
from google.protobuf.internal import enum_type_wrapper as _enum_type_wrapper
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class FinishReason(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    FINISH_REASON_UNSPECIFIED: _ClassVar[FinishReason]
    FINISH_REASON_EOS: _ClassVar[FinishReason]
    FINISH_REASON_LENGTH: _ClassVar[FinishReason]
    FINISH_REASON_CANCELLED: _ClassVar[FinishReason]
    FINISH_REASON_ERROR: _ClassVar[FinishReason]
FINISH_REASON_UNSPECIFIED: FinishReason
FINISH_REASON_EOS: FinishReason
FINISH_REASON_LENGTH: FinishReason
FINISH_REASON_CANCELLED: FinishReason
FINISH_REASON_ERROR: FinishReason

class GenerateRequest(_message.Message):
    __slots__ = ("request_id", "prompt", "max_tokens", "temperature")
    REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    PROMPT_FIELD_NUMBER: _ClassVar[int]
    MAX_TOKENS_FIELD_NUMBER: _ClassVar[int]
    TEMPERATURE_FIELD_NUMBER: _ClassVar[int]
    request_id: str
    prompt: str
    max_tokens: int
    temperature: float
    def __init__(self, request_id: _Optional[str] = ..., prompt: _Optional[str] = ..., max_tokens: _Optional[int] = ..., temperature: _Optional[float] = ...) -> None: ...

class GenerateResponse(_message.Message):
    __slots__ = ("request_id", "generated_text", "tokens_generated", "inference_time_ms")
    REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    GENERATED_TEXT_FIELD_NUMBER: _ClassVar[int]
    TOKENS_GENERATED_FIELD_NUMBER: _ClassVar[int]
    INFERENCE_TIME_MS_FIELD_NUMBER: _ClassVar[int]
    request_id: str
    generated_text: str
    tokens_generated: int
    inference_time_ms: int
    def __init__(self, request_id: _Optional[str] = ..., generated_text: _Optional[str] = ..., tokens_generated: _Optional[int] = ..., inference_time_ms: _Optional[int] = ...) -> None: ...

class GenerateStreamResponse(_message.Message):
    __slots__ = ("request_id", "token", "finished", "tokens_generated")
    REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    TOKEN_FIELD_NUMBER: _ClassVar[int]
    FINISHED_FIELD_NUMBER: _ClassVar[int]
    TOKENS_GENERATED_FIELD_NUMBER: _ClassVar[int]
    request_id: str
    token: str
    finished: bool
    tokens_generated: int
    def __init__(self, request_id: _Optional[str] = ..., token: _Optional[str] = ..., finished: _Optional[bool] = ..., tokens_generated: _Optional[int] = ...) -> None: ...

class Admit(_message.Message):
    __slots__ = ("request_id", "prompt", "max_tokens", "temperature")
    REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    PROMPT_FIELD_NUMBER: _ClassVar[int]
    MAX_TOKENS_FIELD_NUMBER: _ClassVar[int]
    TEMPERATURE_FIELD_NUMBER: _ClassVar[int]
    request_id: str
    prompt: str
    max_tokens: int
    temperature: float
    def __init__(self, request_id: _Optional[str] = ..., prompt: _Optional[str] = ..., max_tokens: _Optional[int] = ..., temperature: _Optional[float] = ...) -> None: ...

class Cancel(_message.Message):
    __slots__ = ("request_id",)
    REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    request_id: str
    def __init__(self, request_id: _Optional[str] = ...) -> None: ...

class EngineRequest(_message.Message):
    __slots__ = ("admit", "cancel")
    ADMIT_FIELD_NUMBER: _ClassVar[int]
    CANCEL_FIELD_NUMBER: _ClassVar[int]
    admit: Admit
    cancel: Cancel
    def __init__(self, admit: _Optional[_Union[Admit, _Mapping]] = ..., cancel: _Optional[_Union[Cancel, _Mapping]] = ...) -> None: ...

class Admitted(_message.Message):
    __slots__ = ("request_id", "slot_id", "prompt_tokens")
    REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    SLOT_ID_FIELD_NUMBER: _ClassVar[int]
    PROMPT_TOKENS_FIELD_NUMBER: _ClassVar[int]
    request_id: str
    slot_id: int
    prompt_tokens: int
    def __init__(self, request_id: _Optional[str] = ..., slot_id: _Optional[int] = ..., prompt_tokens: _Optional[int] = ...) -> None: ...

class Token(_message.Message):
    __slots__ = ("request_id", "slot_id", "text", "token_id", "index")
    REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    SLOT_ID_FIELD_NUMBER: _ClassVar[int]
    TEXT_FIELD_NUMBER: _ClassVar[int]
    TOKEN_ID_FIELD_NUMBER: _ClassVar[int]
    INDEX_FIELD_NUMBER: _ClassVar[int]
    request_id: str
    slot_id: int
    text: str
    token_id: int
    index: int
    def __init__(self, request_id: _Optional[str] = ..., slot_id: _Optional[int] = ..., text: _Optional[str] = ..., token_id: _Optional[int] = ..., index: _Optional[int] = ...) -> None: ...

class Finished(_message.Message):
    __slots__ = ("request_id", "slot_id", "reason", "tokens_generated")
    REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    SLOT_ID_FIELD_NUMBER: _ClassVar[int]
    REASON_FIELD_NUMBER: _ClassVar[int]
    TOKENS_GENERATED_FIELD_NUMBER: _ClassVar[int]
    request_id: str
    slot_id: int
    reason: FinishReason
    tokens_generated: int
    def __init__(self, request_id: _Optional[str] = ..., slot_id: _Optional[int] = ..., reason: _Optional[_Union[FinishReason, str]] = ..., tokens_generated: _Optional[int] = ...) -> None: ...

class Rejected(_message.Message):
    __slots__ = ("request_id", "reason")
    REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    REASON_FIELD_NUMBER: _ClassVar[int]
    request_id: str
    reason: str
    def __init__(self, request_id: _Optional[str] = ..., reason: _Optional[str] = ...) -> None: ...

class StepStats(_message.Message):
    __slots__ = ("step", "active_slots", "free_slots", "waiting", "batch_tokens", "prefill_tokens", "step_time_us", "kv_used", "slots", "waiting_ids", "batch_open")
    STEP_FIELD_NUMBER: _ClassVar[int]
    ACTIVE_SLOTS_FIELD_NUMBER: _ClassVar[int]
    FREE_SLOTS_FIELD_NUMBER: _ClassVar[int]
    WAITING_FIELD_NUMBER: _ClassVar[int]
    BATCH_TOKENS_FIELD_NUMBER: _ClassVar[int]
    PREFILL_TOKENS_FIELD_NUMBER: _ClassVar[int]
    STEP_TIME_US_FIELD_NUMBER: _ClassVar[int]
    KV_USED_FIELD_NUMBER: _ClassVar[int]
    SLOTS_FIELD_NUMBER: _ClassVar[int]
    WAITING_IDS_FIELD_NUMBER: _ClassVar[int]
    BATCH_OPEN_FIELD_NUMBER: _ClassVar[int]
    step: int
    active_slots: int
    free_slots: int
    waiting: int
    batch_tokens: int
    prefill_tokens: int
    step_time_us: int
    kv_used: int
    slots: _containers.RepeatedCompositeFieldContainer[SlotState]
    waiting_ids: _containers.RepeatedScalarFieldContainer[str]
    batch_open: bool
    def __init__(self, step: _Optional[int] = ..., active_slots: _Optional[int] = ..., free_slots: _Optional[int] = ..., waiting: _Optional[int] = ..., batch_tokens: _Optional[int] = ..., prefill_tokens: _Optional[int] = ..., step_time_us: _Optional[int] = ..., kv_used: _Optional[int] = ..., slots: _Optional[_Iterable[_Union[SlotState, _Mapping]]] = ..., waiting_ids: _Optional[_Iterable[str]] = ..., batch_open: _Optional[bool] = ...) -> None: ...

class SlotState(_message.Message):
    __slots__ = ("slot_id", "request_id", "n_past", "prompt_tokens", "tokens_generated")
    SLOT_ID_FIELD_NUMBER: _ClassVar[int]
    REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    N_PAST_FIELD_NUMBER: _ClassVar[int]
    PROMPT_TOKENS_FIELD_NUMBER: _ClassVar[int]
    TOKENS_GENERATED_FIELD_NUMBER: _ClassVar[int]
    slot_id: int
    request_id: str
    n_past: int
    prompt_tokens: int
    tokens_generated: int
    def __init__(self, slot_id: _Optional[int] = ..., request_id: _Optional[str] = ..., n_past: _Optional[int] = ..., prompt_tokens: _Optional[int] = ..., tokens_generated: _Optional[int] = ...) -> None: ...

class KvPressure(_message.Message):
    __slots__ = ("kind", "request_id", "slot_id")
    class Kind(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
        __slots__ = ()
        KIND_UNSPECIFIED: _ClassVar[KvPressure.Kind]
        KIND_ROLLBACK: _ClassVar[KvPressure.Kind]
        KIND_EVICT: _ClassVar[KvPressure.Kind]
    KIND_UNSPECIFIED: KvPressure.Kind
    KIND_ROLLBACK: KvPressure.Kind
    KIND_EVICT: KvPressure.Kind
    KIND_FIELD_NUMBER: _ClassVar[int]
    REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    SLOT_ID_FIELD_NUMBER: _ClassVar[int]
    kind: KvPressure.Kind
    request_id: str
    slot_id: int
    def __init__(self, kind: _Optional[_Union[KvPressure.Kind, str]] = ..., request_id: _Optional[str] = ..., slot_id: _Optional[int] = ...) -> None: ...

class EngineInfo(_message.Message):
    __slots__ = ("policy", "n_slots", "per_seq_ctx", "n_batch", "model")
    POLICY_FIELD_NUMBER: _ClassVar[int]
    N_SLOTS_FIELD_NUMBER: _ClassVar[int]
    PER_SEQ_CTX_FIELD_NUMBER: _ClassVar[int]
    N_BATCH_FIELD_NUMBER: _ClassVar[int]
    MODEL_FIELD_NUMBER: _ClassVar[int]
    policy: str
    n_slots: int
    per_seq_ctx: int
    n_batch: int
    model: str
    def __init__(self, policy: _Optional[str] = ..., n_slots: _Optional[int] = ..., per_seq_ctx: _Optional[int] = ..., n_batch: _Optional[int] = ..., model: _Optional[str] = ...) -> None: ...

class EngineEvent(_message.Message):
    __slots__ = ("admitted", "token", "finished", "stats", "rejected", "kv_pressure", "info")
    ADMITTED_FIELD_NUMBER: _ClassVar[int]
    TOKEN_FIELD_NUMBER: _ClassVar[int]
    FINISHED_FIELD_NUMBER: _ClassVar[int]
    STATS_FIELD_NUMBER: _ClassVar[int]
    REJECTED_FIELD_NUMBER: _ClassVar[int]
    KV_PRESSURE_FIELD_NUMBER: _ClassVar[int]
    INFO_FIELD_NUMBER: _ClassVar[int]
    admitted: Admitted
    token: Token
    finished: Finished
    stats: StepStats
    rejected: Rejected
    kv_pressure: KvPressure
    info: EngineInfo
    def __init__(self, admitted: _Optional[_Union[Admitted, _Mapping]] = ..., token: _Optional[_Union[Token, _Mapping]] = ..., finished: _Optional[_Union[Finished, _Mapping]] = ..., stats: _Optional[_Union[StepStats, _Mapping]] = ..., rejected: _Optional[_Union[Rejected, _Mapping]] = ..., kv_pressure: _Optional[_Union[KvPressure, _Mapping]] = ..., info: _Optional[_Union[EngineInfo, _Mapping]] = ...) -> None: ...

class TraceHeader(_message.Message):
    __slots__ = ("version", "source", "policy", "n_slots", "per_seq_ctx", "n_batch", "model", "workload")
    VERSION_FIELD_NUMBER: _ClassVar[int]
    SOURCE_FIELD_NUMBER: _ClassVar[int]
    POLICY_FIELD_NUMBER: _ClassVar[int]
    N_SLOTS_FIELD_NUMBER: _ClassVar[int]
    PER_SEQ_CTX_FIELD_NUMBER: _ClassVar[int]
    N_BATCH_FIELD_NUMBER: _ClassVar[int]
    MODEL_FIELD_NUMBER: _ClassVar[int]
    WORKLOAD_FIELD_NUMBER: _ClassVar[int]
    version: int
    source: str
    policy: str
    n_slots: int
    per_seq_ctx: int
    n_batch: int
    model: str
    workload: str
    def __init__(self, version: _Optional[int] = ..., source: _Optional[str] = ..., policy: _Optional[str] = ..., n_slots: _Optional[int] = ..., per_seq_ctx: _Optional[int] = ..., n_batch: _Optional[int] = ..., model: _Optional[str] = ..., workload: _Optional[str] = ...) -> None: ...

class Arrived(_message.Message):
    __slots__ = ("request_id", "max_tokens", "priority")
    REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    MAX_TOKENS_FIELD_NUMBER: _ClassVar[int]
    PRIORITY_FIELD_NUMBER: _ClassVar[int]
    request_id: str
    max_tokens: int
    priority: int
    def __init__(self, request_id: _Optional[str] = ..., max_tokens: _Optional[int] = ..., priority: _Optional[int] = ...) -> None: ...

class GatewayEvent(_message.Message):
    __slots__ = ("arrived",)
    ARRIVED_FIELD_NUMBER: _ClassVar[int]
    arrived: Arrived
    def __init__(self, arrived: _Optional[_Union[Arrived, _Mapping]] = ...) -> None: ...

class Gap(_message.Message):
    __slots__ = ("dropped",)
    DROPPED_FIELD_NUMBER: _ClassVar[int]
    dropped: int
    def __init__(self, dropped: _Optional[int] = ...) -> None: ...

class TraceEvent(_message.Message):
    __slots__ = ("t_us", "header", "gateway", "engine", "gap")
    T_US_FIELD_NUMBER: _ClassVar[int]
    HEADER_FIELD_NUMBER: _ClassVar[int]
    GATEWAY_FIELD_NUMBER: _ClassVar[int]
    ENGINE_FIELD_NUMBER: _ClassVar[int]
    GAP_FIELD_NUMBER: _ClassVar[int]
    t_us: int
    header: TraceHeader
    gateway: GatewayEvent
    engine: EngineEvent
    gap: Gap
    def __init__(self, t_us: _Optional[int] = ..., header: _Optional[_Union[TraceHeader, _Mapping]] = ..., gateway: _Optional[_Union[GatewayEvent, _Mapping]] = ..., engine: _Optional[_Union[EngineEvent, _Mapping]] = ..., gap: _Optional[_Union[Gap, _Mapping]] = ...) -> None: ...
