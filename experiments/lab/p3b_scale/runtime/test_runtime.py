"""CPU-only transport and parity checks against the pinned SGLang implementation."""
import json
from array import array
import threading
from types import SimpleNamespace
import unittest

try:
    from sglang.srt.managers.kv_control import service
    from sglang.srt.mem_cache.unified_cache.kv_control_adapter import (
        UnifiedCacheExecutor, ComponentType, RadixKey,
    )
except ModuleNotFoundError as error:
    if error.name != "sglang":
        raise
    raise unittest.SkipTest("Requires the pinned WSL runtime") from error


def child(parent, salt, tokens, gpu, host):
    key = RadixKey(array("q", tokens), cache_salt="prefix:" + salt)
    values = list(range(len(tokens)))
    data = SimpleNamespace(value=values if gpu else None, host_value=values if host else None,
                           lock_ref=0, host_lock_ref=0)
    node = SimpleNamespace(key=key, children={}, component_data={ComponentType.FULL: data},
                           load_back_pending_id=None, write_through_pending_id=None, parent=parent)
    parent.children[key.child_key_at(0, getattr(parent, "page_size", 2))] = node
    return node


class BatchTest(unittest.TestCase):
    def setUp(self):
        cfg = service.ServiceConfig(namespace="test")
        owner = threading.get_ident()
        root = SimpleNamespace(children={})
        self.nodes: dict[int, SimpleNamespace] = {}
        self.head = self.nodes[1] = child(root, "a", [1, 2], True, False)
        self.tail = self.nodes[2] = child(self.head, "a", [3, 4, 7, 8], False, True)
        self.other = self.nodes[3] = child(root, "b", [1, 2], True, True)
        pool = SimpleNamespace(available_size=lambda: 18)
        cache = SimpleNamespace(ongoing_load_back={}, sidecar_pool_specs=(), _kv_control_unsupported_reason=None,
                                _kv_control_owner_thread=owner, window_slots=lambda: (),
                                cache_controller=SimpleNamespace(mem_pool_host=pool))
        executor = UnifiedCacheExecutor.__new__(UnifiedCacheExecutor)
        executor.core = SimpleNamespace(root_node=root, page_size=2, enable_hicache=True,
                                        component_types=(ComponentType.FULL,), enable_external_cache_linker=False,
                                        node_by_id=self.nodes.get)
        executor.cache, executor.config, executor._thread = cache, cfg.cache_config(), owner
        executor.control_state = SimpleNamespace(generation=0, clock=lambda: 1.0)
        executor.generation, executor.host_control = 0, True
        executor.engine_epoch, executor.engine_id, executor.layout_id = "epoch", "engine", "layout"
        executor.cache_salt_transform = lambda s: "prefix:" + s
        self.server = service.KVControlService.__new__(service.KVControlService)
        self.server.cache, self.server.config, self.server.tp_size = cache, cfg, 1
        registry = SimpleNamespace(validate_context=lambda c: None)
        self.server.control = SimpleNamespace(executor=executor, registry=registry)
        self.server.cache_watermark = lambda: 42
        self.context = dict(engine_epoch="epoch", engine_id="engine", namespace="test", caller_id="lab")
        self.targets = [dict(kind="tokens", token_ids=[1, 2, 3, 4, 5, 6], namespace="test", cache_salt=s)
                        for s in ("a", "b", "cold")]

    def call(self, kind="residency_batch", **args):
        out = service.dispatch(self.server, dict(context=self.context, kind=kind, **args))
        return json.loads(json.dumps(out))

    def batch(self, **args):
        reply = self.call(**args)
        self.assertTrue(reply["success"], reply)
        return reply["data"]

    def test_native_residency_parity_and_mutation(self):
        result = self.batch(targets=self.targets)
        self.assertEqual(result["unavailable"], [])
        self.assertEqual(result["host_free_tokens"], 18)
        for target in self.targets:
            for tier in ("gpu", "host"):
                data = self.call("residency", target=target, location={"tier": tier})["data"]
                expected = [[r["descriptor"]["start_token"], r["descriptor"]["end_token"]] for r in data["items"]]
                self.assertEqual(result["coverage"][target["cache_salt"]][tier], expected)
        self.assertEqual(result["coverage"]["a"], {"gpu": [[0, 2]], "host": [[2, 4]]})
        self.tail.component_data[ComponentType.FULL].host_value = None
        self.assertEqual(self.batch(sids=["a"])["coverage"]["a"]["host"], [])

    def test_pending_is_explicit_and_does_not_block_other_sessions(self):
        self.batch(targets=self.targets)
        for node, attr in ((self.head, "load_back_pending_id"), (self.tail, "write_through_pending_id")):
            setattr(node, attr, 1)
            self.assertEqual(self.batch(sids=["a"])["unavailable"], ["a"])
            setattr(node, attr, None)
        self.server.cache.ongoing_load_back[2] = True
        result = self.batch(sids=["a", "b"])
        self.assertEqual(result["unavailable"], ["a"])
        self.assertEqual(set(result["coverage"]), {"b"})
        self.server.cache.ongoing_load_back.clear()
        self.assertIn("a", self.batch(sids=["a"])["coverage"])

    def test_invalid_and_stale_prefixes(self):
        self.assertFalse(self.call(targets=self.targets + [self.targets[0]])["success"])
        self.assertFalse(self.call(sids=["a"])["success"])
        self.assertFalse(self.call(targets=[dict(self.targets[0], token_ids=[1])])["success"])
        self.batch(targets=self.targets)
        self.assertFalse(self.call(sids=["a", "a"])["success"])
        self.assertFalse(self.call(targets=[dict(self.targets[0], token_ids=[5, 6])])["success"])
        self.context["caller_id"] = "another"
        self.assertFalse(self.call(sids=["a"])["success"])
        self.context["caller_id"] = "lab"
        self.server.control.executor.control_state.generation = 1
        self.assertEqual(self.call(sids=["a"])["error"]["code"], "stale_epoch")

    def test_incorrect_physical_length_fails_closed(self):
        self.other.component_data[ComponentType.FULL].host_value = [1]
        self.assertFalse(self.call(targets=self.targets)["success"])
        self.assertFalse(self.call(sids=["a"])["success"])

    def test_capabilities_and_owner_checks(self):
        self.assertEqual(service.dispatch(None, {"kind": "capabilities"})["data"]["enabled"], False)
        self.server.cache._kv_control_owner_thread = -1
        self.assertEqual(self.call(targets=self.targets)["error"]["code"], "wrong_owner")
        self.server.cache._kv_control_owner_thread = threading.get_ident()
        self.server.tp_size = 2
        self.assertEqual(self.call(targets=self.targets)["error"]["code"], "unsupported")

    def test_registration_in_chunks_retains_only_static_inputs(self):
        self.batch(targets=self.targets[:2])
        self.batch(targets=self.targets[2:])
        self.server.cache.cache_controller.mem_pool_host.available_size = lambda: 2
        self.head.component_data[ComponentType.FULL].value = None
        self.server.cache.ongoing_load_back[3] = True
        data = self.batch(sids=["a", "b", "cold"])
        self.assertEqual(data["host_free_tokens"], 2)
        self.assertEqual(data["coverage"]["a"]["gpu"], [])
        self.assertEqual(data["coverage"]["cold"], {"gpu": [], "host": []})
        self.assertEqual(data["unavailable"], ["b"])

    def test_128_requests_one_dispatch(self):
        prefixes = []
        core = self.server.control.executor.core
        core.page_size = core.root_node.page_size = 64
        for i in range(128):
            sid = f"wave{i}"
            tokens = list(range(1024))
            child(self.server.control.executor.core.root_node, sid, tokens, True, i % 2)
            prefixes.append(dict(kind="tokens", token_ids=tokens, namespace="test", cache_salt=sid))
        self.batch(targets=prefixes)
        result = self.batch(sids=[p["cache_salt"] for p in prefixes])
        self.assertEqual(len(result["coverage"]), 128)
        self.assertEqual(result["coverage"]["wave1"]["host"], [[0, 1024]])
        self.assertEqual(result["coverage"]["wave0"]["host"], [])
        print("128-prefix owner duration (us):", result["owner_us"])
        for target in prefixes:
            for tier in ("gpu", "host"):
                old = self.call("residency", target=target, location={"tier": tier})["data"]
                expected = [[r["descriptor"]["start_token"], r["descriptor"]["end_token"]] for r in old["items"]]
                self.assertEqual(result["coverage"][target["cache_salt"]][tier], expected)


if __name__ == "__main__":
    unittest.main()
