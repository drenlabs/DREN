# SPDX-License-Identifier: GPL-3.0-only
"""A tab-scoped pointer. No native input injection or model-supplied JavaScript."""
import json
import weakref

import shiboken6
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt, QTimer, QVariantAnimation, QEasingCurve
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QApplication, QWidget

from glass_theme import theme, PINK

# Inserted in the same isolated world as the text extractor. The model receives
# rendered labels and opaque indices, never arbitrary selectors, scripts, input
# values, credentials, cookies or raw markup. Keep references in the renderer.
MAP_CONTROLS = r"""
    const visible = el => {
        if (!el?.isConnected || el.form || el.closest(blocked + ',[aria-disabled="true" i],[download]') ||
            !el.checkVisibility({opacityProperty:true,visibilityProperty:true})) return null;
        const box=el.getBoundingClientRect(), x=box.left+box.width/2, y=box.top+box.height/2;
        if (x<0 || y<0 || x>=innerWidth || y>=innerHeight || !el.contains(document.elementFromPoint(x,y))) return null;
        // The label uses the same painted-text checks as the page. innerText
        // can include invisible descendants, even on an otherwise live link.
        const label=snapshot(el, 12, 120, 160).trim().replace(/\s+/g,' ').slice(0,90);
        if (!label || (el.tagName==='A' && (!/^https?:$/.test(el.protocol) || el.username || el.password))) return null;
        return {x,y,label,kind:el.tagName.toLowerCase(),href:el.href||''};
    };
    const targets = [], controls = [], controlsDeadline = performance.now() + 60;
    for(const el of document.querySelectorAll('a[href],button,summary,h1,h2,h3')) {
        if (targets.length>=24 || performance.now()>controlsDeadline) break;
        const info=visible(el);
        if (!info) continue;
        targets.push({el,info});
        // A nested nav is still part of its surrounding header or footer.
        const region=landmark(el.closest('footer,header,[role="contentinfo" i],[role="banner" i]') ||
                              el.closest('nav,[role="navigation" i]'));
        controls.push({id:targets.length,label:info.label,kind:info.kind,region});
    }
    globalThis.drenPage={targets,visible,href:location.href};
"""

# Resolve again on approval, in the same task as activation. A moved, replaced
# or covered element cannot inherit approval for the original target.
_INTERACT = r"""
(() => {
    const page=globalThis.drenPage, command=COMMAND;
    if(!page || document.visibilityState!=='visible' || location.href!==page.href) return '';
    if (command.verifyEdge) {
        // Check the same scroller on a later frame, after layout and scroll handlers.
        // Only follow new content at the bottom, never fight a user's scroll.
        const edge=page.edge;
        if(!edge || !edge.area.isConnected || !edge.area.clientHeight) return '';
        const {area,x,y}=edge;
        const target=command.scroll>0 ? Math.max(0,area.scrollHeight-area.clientHeight) : 0;
        if (Math.abs(area.scrollTop-target)<=1) {
            globalThis.drenPage=null;
            return JSON.stringify({x,y,reached:true});
        }
        // Qt may reclaim the permission row between the read and the
        // scroll. Chrome clamps the original position to the taller view.
        const clamped=Math.max(0,edge.height-area.clientHeight);
        const stayed=Math.abs(area.scrollTop-edge.target)<=1 || Math.abs(area.scrollTop-clamped)<=1;
        if (target>edge.target && stayed && command.retry) {
            edge.target=target;
            edge.height=area.scrollHeight;
            area.scrollTo({top:target,behavior:'instant'});
            return JSON.stringify({x,y,settling:true});
        }
        globalThis.drenPage=null;
        return JSON.stringify({x,y,reached:false});
    }
    if (page.edge) return '';
    if (command.scroll) {
        // Many document viewers and app shells scroll a central article
        // inside a fixed viewport. Choose the largest visible scroll surface
        // at a central hit point, never an editable control or a hidden node.
        const root = document.scrollingElement;
        let area = root, x = innerWidth*.84, y = innerHeight*.55, best = 0;
        for (const u of [.5,.35,.65]) {
            const hit = document.elementFromPoint(innerWidth*u,innerHeight*.5);
            for (let el=hit; el && el!==root; el=el.parentElement) {
                if (el.scrollHeight<=el.clientHeight+1 ||
                    !['auto','scroll','overlay'].includes(getComputedStyle(el).overflowY) ||
                    el.closest('form,input,textarea,select,[contenteditable],[role="textbox"],[inert],[hidden]')) continue;
                const rect=el.getBoundingClientRect();
                const left=Math.max(0,rect.left), right=Math.min(innerWidth,rect.right);
                const top=Math.max(0,rect.top), bottom=Math.min(innerHeight,rect.bottom);
                const size=(right-left)*(bottom-top);
                if (size>best && size>=innerWidth*innerHeight*.18) {
                    area=el; best=size; x=left+(right-left)*.84; y=top+(bottom-top)*.55;
                }
            }
        }
        if (!area || !area.clientHeight) return '';
        if (command.edge) {
            const target=command.scroll>0 ? Math.max(0,area.scrollHeight-area.clientHeight) : 0;
            globalThis.drenPage={href:page.href,edge:{area,x,y,target,height:area.scrollHeight}};
            area.scrollTo({top:target,behavior:'instant'});
            return JSON.stringify({x,y,settling:true});
        }
        const before=area.scrollTop;
        const step=Math.max(1,Math.round(Math.min(area.clientHeight,innerHeight)*.72));
        area.scrollBy({top:step*command.scroll,behavior:'instant'});
        const moved=(area.scrollTop-before)*command.scroll>0;
        globalThis.drenPage=null;
        return JSON.stringify({x,y,moved});
    }
    const item=page.targets[command.id-1];
    if (!item) return '';
    const now=page.visible(item.el);
    if (!now || now.label!==item.info.label || now.href!==item.info.href) return '';
    if (command.click) {
        if (!['a','button','summary'].includes(now.kind) || item.el.form ||
            Math.abs(now.x-command.x)>3 || Math.abs(now.y-command.y)>3) return '';
        globalThis.drenPage=null;
        // Scripted window.open is disabled. Keep an explicit link navigation
        // inside this tab even when the site requests another window.
        if (now.kind==='a' && (item.el.target || document.querySelector('base[target]'))) {
            location.assign(now.href);
        } else item.el.click();
    }
    return JSON.stringify({x:now.x,y:now.y,label:now.label,kind:now.kind,w:innerWidth,h:innerHeight});
})()
"""


class TabPointer(QWidget):
    """A mouse-transparent marker painted only inside the browser viewport."""
    def __init__(self, view):
        super().__init__(view)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WA_NoSystemBackground)
        self.setFixedSize(39, 42)
        self.setFocusPolicy(Qt.NoFocus)
        self.setAccessibleName("Agent pointer")
        self.slide = QVariantAnimation(self)
        self.slide.setEasingCurve(QEasingCurve.OutCubic)
        self.slide.setDuration(190)
        self.slide.valueChanged.connect(self.move)
        self.timeout = QTimer(self, singleShot=True, interval=2050)
        self.timeout.timeout.connect(self.reset)
        self.hide()

    def reset(self):
        self.timeout.stop()
        self.slide.stop()
        self.hide()

    def hover(self, x, y):
        """Deliver a button-free move inside this renderer, never to the OS."""
        view = self.parentWidget()
        surface = view.focusProxy()
        if not surface or not view.isAncestorOf(surface) or not surface.isVisible():
            return False
        pos = QPointF(x, y) * view.zoomFactor()
        local = surface.mapFrom(view, pos)
        if not surface.rect().contains(local.toPoint()):
            return False
        event = QMouseEvent(QEvent.MouseMove, local, view.mapTo(view.window(), pos),
                            view.mapToGlobal(pos), Qt.NoButton, Qt.NoButton, Qt.NoModifier)
        QApplication.sendEvent(surface, event)
        return True

    def point(self, x, y, hold=False):
        self.timeout.stop()
        self.slide.stop()
        view = self.parentWidget()
        zoom = view.zoomFactor()
        end = QPoint(round(x * zoom) - 8, round(y * zoom) - 7)
        start = self.pos() if self.isVisible() else view.rect().center()
        self.show()
        self.raise_()
        if theme().motion and theme().intensity:
            self.move(start)
            self.slide.setStartValue(start)
            self.slide.setEndValue(end)
            self.slide.start()
        else:
            self.move(end)
        if not hold:
            self.timeout.start()

    def paintEvent(self, _):
        with QPainter(self) as p:
            p.setRenderHint(QPainter.Antialiasing)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(255, 70, 169, 65))
            p.drawEllipse(QPointF(10, 10), 10, 10)
            arrow = QPainterPath(QPointF(8, 7))
            for point in ((13, 32), (18, 25), (24, 36), (30, 33), (24, 22), (33, 21)):
                arrow.lineTo(*point)
            arrow.closeSubpath()
            p.setBrush(QColor(PINK))
            p.setPen(QPen(QColor('white'), 1.7, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            p.drawPath(arrow)


def interact(pane, command, callback):
    from PySide6.QtWebEngineCore import QWebEngineScript
    ref = weakref.ref(pane)
    def finished(raw):
        pane = ref()
        if not pane or not shiboken6.isValid(pane):
            return
        try:
            result = json.loads(raw)
        except (ValueError, TypeError):
            result = None
        callback(result)
    pane.page.runJavaScript(_INTERACT.replace('COMMAND', json.dumps(command, allow_nan=False)),
                            QWebEngineScript.ApplicationWorld, finished)
