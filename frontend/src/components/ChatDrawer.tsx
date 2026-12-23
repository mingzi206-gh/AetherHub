import { useState } from 'react';
import type { DeployedService } from '../types';
import { ChatWorkspace } from './ChatWorkspace';

interface ChatDrawerProps {
  service: DeployedService | null;
  services: DeployedService[];
  healthServices?: Record<string, { ready: boolean; label: string }>;
  onClose: () => void;
  onExpandToWorkspace: (serviceId: string, threadId: string) => void;
  onNotify?: (msg: string, tone?: 'info' | 'error') => void;
}

export function ChatDrawer({
  service,
  services,
  healthServices,
  onClose,
  onExpandToWorkspace,
  onNotify,
}: ChatDrawerProps) {
  const [wide, setWide] = useState(false);

  if (!service) return null;

  return (
    <div className="fixed inset-0 z-50 flex justify-end bg-black/20 backdrop-blur-[2px]" onClick={onClose}>
      <div
        className={`flex h-full w-full flex-col border-l border-[#E6E8EC] bg-white shadow-2xl transition-[max-width] duration-200 ${
          wide ? 'max-w-[900px]' : 'max-w-[540px]'
        }`}
        onClick={(e) => e.stopPropagation()}
      >
        <ChatWorkspace
          mode="drawer"
          services={services}
          healthServices={healthServices}
          initialServiceId={service.id}
          wideDrawer={wide}
          onToggleWideDrawer={() => setWide((v) => !v)}
          onExpandToWorkspace={(svcId, threadId) => {
            onClose();
            onExpandToWorkspace(svcId, threadId);
          }}
          onCloseDrawer={onClose}
          onNotify={onNotify}
        />
      </div>
    </div>
  );
}
