# Built-in plugins

First-party plugins that ship inside Anvil-LLM itself. They are loaded like any other plugin
(same `ctx` API, same permissions, crash isolation, enable/disable on the Plugins page), but they
come with Anvil's own code, so they need no separate `plugin.sig` and can't be uninstalled, only
turned off. They are all Free. Third-party plugins go in `data/plugins/<id>/`.
