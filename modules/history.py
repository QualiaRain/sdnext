"""
TODO: apply metadata, preview, load/save
"""

import sys
import datetime as dt
from collections import deque
import torch
from modules import shared, devices
from modules.logger import log


class Item:
    latent: torch.Tensor | None = None
    size: int = 0
    preview: str | None = None
    info: str | None = None
    ops: list = []
    images: list | None = None
    result: bool = False
    nested: bool = False

    def __init__(self, latent, preview=None, info=None, ops=None, images=None):
        if ops is None:
            ops = []
        self.ts = dt.datetime.now().replace(microsecond=0)
        self.name = self.ts.strftime('%Y-%m-%d %H:%M:%S')
        if torch.is_tensor(latent):
            self.latent = latent.detach().clone().to(devices.cpu)
            self.size = sys.getsizeof(self.latent.storage())
        self.preview = preview
        self.info = info
        self.ops = ops.copy()
        self.result = images is not None # the entry processing adds when a batch is finished, after the latents of its passes
        if 'video' in ops:
            self.images = None
        else:
            self.images = images

    def __str__(self):
        if self.latent is not None:
            return f'Item(ts="{self.name}" ops={self.ops} latent={list(self.latent.shape)} size={self.size})'
        elif self.images is not None:
            return f'Item(ts="{self.name}" ops={self.ops} images={len(self.images) if isinstance(self.images, list) else self.images})'
        else:
            return f'Item(ts="{self.name}" ops={self.ops} unknown content)'


class History:
    def __init__(self):
        self.index = -1
        self.selected_item = None # the entry select() chose: runs added before the next read move its position
        self.nested = False # set while a pass runs inside another run, such as a detail pass on a crop
        self.latents = deque(maxlen=1024)

    def __str__(self):
        return f'History(count={self.count} size={self.size})'

    @property
    def count(self):
        return len(self.latents)

    @property
    def size(self):
        s = 0
        for item in self.latents:
            s += item.size
        return s

    @property
    def list(self):
        log.info(f'History: items={self.count}/{shared.opts.latent_history} size={self.size}')
        return [item.name for item in self.latents if item.latent is not None]

    @property
    def selected(self):
        items = list(self.latents) # index 0 is the newest entry
        if self.selected_item is not None:
            self.index = next((i for i, item in enumerate(items) if item is self.selected_item), -1)
            if self.index == -1:
                log.warning(f'History: selected entry is no longer stored: time={self.selected_item.ts} count={self.count}') # trimmed or cleared since it was selected: use the last run
            self.selected_item = None
        explicit = 0 <= self.index < len(items)
        start = self.index if explicit else 0
        self.index = -1
        if not explicit and shared.opts.latent_history == 0: # nothing is stored now, what is left is older than the option
            return None, -1
        nested = explicit and items[start].nested # the entries of a detail pass are only reached by selecting one
        for current_index in range(start, len(items)):
            item = items[current_index]
            if item.nested and not nested:
                continue
            if item.latent is not None:
                log.debug(f'History get: index={current_index} time={item.ts} shape={list(item.latent.shape)} dtype={item.latent.dtype} count={self.count}')
                return item.latent.to(devices.device), current_index if explicit else -1 # -1: nothing was selected, this is the last run
            if item.result and current_index > start: # reached an older batch: the one we started from left no latent
                break
        return None, -1

    @property
    def batches(self):
        """Last latent of each batch of the last run, by the batch number in its infotext (Index: batch x image)."""
        from modules import infotext
        found = {}
        if shared.opts.latent_history == 0: # as in selected
            return found
        taken = False # the newest latent of a batch is the one of its last pass
        for index, item in enumerate(self.latents): # index 0 is the newest entry
            if item.nested:
                continue
            if item.result and index > 0: # an older batch begins at its result entry
                taken = False
            if item.latent is None or taken:
                continue
            taken = True
            number = infotext.parse(item.info).get('Index-1', None) if isinstance(item.info, str) else None
            if not isinstance(number, int) or (len(found) > 0 and number >= min(found)): # batch numbers fall towards older entries until an earlier run begins
                break
            found[number] = item.latent
            if number == 1:
                break
        return found

    @property
    def last_item(self):
        return self.latents[0] if self.count > 0 else None

    @property
    def last_image(self):
        if self.count == 0:
            return None
        for item in self.latents:
            if item.images is not None:
                return item.images
        return None

    @property
    def last_latent(self):
        if self.count == 0:
            return None
        for item in self.latents:
            if item.latent is not None and not item.nested: # a detail pass stores the latent of its crop
                return item.latent
        return None

    def find(self, name):
        for i, item in enumerate(self.latents):
            if item.name == name:
                return i
        return -1

    def select(self, name):
        """Select an entry by name for the next read of selected and return its current index."""
        self.index = self.find(name)
        self.selected_item = self.latents[self.index] if self.index >= 0 else None
        return self.index

    def add(self, latent, preview=None, info=None, ops=None, images=None):
        if ops is None:
            ops = []
        ops = list(dict.fromkeys(ops))
        shared.state.latent_history += 1
        if shared.opts.latent_history == 0:
            return
        item = Item(latent, preview, info, ops, images)
        item.nested = self.nested
        self.latents.appendleft(item)
        if item.images is not None: # last_image only returns the newest item with images, so images of older items would only hold memory
            for older in self.latents:
                if older is not item:
                    older.images = None
        while self.count > max(shared.opts.latent_history, 0): # also trims to a lowered size
            self.latents.pop()
        log.debug(f'History: len={self.count} add={item}')

    def clear(self):
        self.latents.clear()

    def load(self):
        pass

    def save(self):
        pass
